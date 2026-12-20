"""AnalyzerClient：Monaka の MCP の出力を MitzMame の解析の形に変える（MCP 設計書 3.2）

- 起動時に list_tools で Monaka のツールを調べ、あるものを使う。
  ``analyze`` / ``suw_nbest`` / ``suw_candidates`` / ``chunk_suw`` は Monaka 側に追加を依頼しているツール（設計書 4章）。
- ないときは、今の ``segment_luw`` と、同じ UniDic を fugashi で引く補い（unidic.py）で動く。
- 結果は（文・ツール・引数・解析器の版）をキーにキャッシュする。
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..core.models import (Analysis, AnalyzerInfo, CharSpan, Luw, LuwScore, ScoredAnalysis, SentenceIn, Suw,
                           WordCandidate, attach_offsets, check_suw_sequence)


class AnalyzerError(RuntimeError):
    pass


class AnalysisCacheStore(Protocol):
    def get(self, key: str) -> dict | None: ...
    def put(self, key: str, tool: str, value: dict) -> None: ...


class MemoryCache:
    def __init__(self) -> None:
        self.data: dict[str, dict] = {}

    def get(self, key: str) -> dict | None:
        return self.data.get(key)

    def put(self, key: str, tool: str, value: dict) -> None:
        self.data[key] = value


class DbCache:
    """作業用DBの analysis 表に保存するキャッシュ"""

    def __init__(self, session_factory) -> None:
        self.sf = session_factory

    def get(self, key: str) -> dict | None:
        from sqlalchemy import select

        from ..core.db import AnalysisCache
        with self.sf() as s:
            row = s.scalar(select(AnalysisCache).where(AnalysisCache.key == key))
            return row.result if row else None

    def put(self, key: str, tool: str, value: dict) -> None:
        from ..core.db import AnalysisCache
        with self.sf() as s:
            s.add(AnalysisCache(key=key, tool=tool, result=value))
            try:
                s.commit()
            except Exception:  # 同じキーを同時に書いたとき
                s.rollback()


@dataclass
class MonakaConfig:
    """Monaka MCP への接続（configs/mitzmame.toml の [analyzer]）"""

    command: str | None = "monaka_mcp"  # stdio のとき
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None              # Streamable HTTP のとき（例 http://127.0.0.1:8100/mcp）
    api_key_env: str | None = None      # HTTP の API キーを入れた環境変数の名前
    dic: str = "gendai"
    model: str | None = None            # 記録用（Monaka 側の設定と合わせる）
    supplement: bool = True             # 足りない項目を fugashi で補うか（Monaka に analyze があれば使わない）
    batch_size: int = 50                # analyze に一度に渡す文数（Monaka の MONAKA_MCP_MAX_SENTENCES 以下にする）


def _structured(result) -> Any:
    """CallToolResult から結果を取り出す（structuredContent があればそれ、なければ text を JSON として読む）"""
    if getattr(result, "is_error", False) or getattr(result, "isError", False):
        texts = [getattr(c, "text", "") for c in result.content]
        raise AnalyzerError("Monaka MCP error: " + " ".join(texts))
    sc = getattr(result, "structured_content", None)
    if sc is None:
        sc = getattr(result, "structuredContent", None)
    if sc is not None:
        # 戻り値が str のツールは {"result": "..."} に包まれる
        if isinstance(sc, dict) and set(sc) == {"result"} and isinstance(sc["result"], str):
            return json.loads(sc["result"])
        return sc
    text = "".join(getattr(c, "text", "") for c in result.content)
    return json.loads(text)


def _bearer(key: str):
    import httpx2

    class _Bearer(httpx2.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = f"Bearer {key}"
            yield request

    return _Bearer()


class MonakaAnalyzer:
    """Monaka MCP の AnalyzerClient"""

    def __init__(self, server: Any = None, config: MonakaConfig | None = None,
                 cache: AnalysisCacheStore | None = None) -> None:
        """
        Args:
            server: mcp.Client に渡すもの（MCPServer のインスタンス、URL、StdioServerParameters）。
                省略時は config から作る。
        """
        self.config = config or MonakaConfig()
        self._server = server
        self.cache = cache or MemoryCache()
        self._stack: AsyncExitStack | None = None
        self.client = None
        self.tools: set[str] = set()
        self.server_version: str | None = None
        self._tagger = None

    # --- 接続 ---
    def _server_target(self):
        if self._server is not None:
            return self._server
        c = self.config
        if c.url:
            return c.url
        from mcp import StdioServerParameters
        return StdioServerParameters(command=c.command or "monaka_mcp", args=c.args,
                                     env={**os.environ, **c.env})

    async def __aenter__(self) -> "MonakaAnalyzer":
        from mcp import Client

        self._stack = AsyncExitStack()
        target = self._server_target()
        kwargs = {}
        if isinstance(target, str) and self.config.api_key_env:
            kwargs["auth"] = _bearer(os.environ[self.config.api_key_env])
        self.client = await self._stack.enter_async_context(Client(target, **kwargs))
        tools = await self.client.list_tools()
        self.tools = {t.name for t in tools.tools}
        self.server_version = getattr(self.client.server_info, "version", None)
        if "segment_luw" not in self.tools and "analyze" not in self.tools:
            raise AnalyzerError(f"Monaka MCP に segment_luw も analyze もありません: {sorted(self.tools)}")
        return self

    async def __aexit__(self, *exc) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None

    # --- 能力 ---
    @property
    def capabilities(self) -> dict[str, bool]:
        sup = self.config.supplement
        return {
            "analyze": "analyze" in self.tools,
            "nbest": "suw_nbest" in self.tools or sup,
            "candidates": "suw_candidates" in self.tools,
            "chunk": "chunk_suw" in self.tools,
            "luw_scores": "analyze" in self.tools,
        }

    def _tagger_for(self, dic: str):
        from .unidic import UniDicTagger
        if self._tagger is None or self._tagger.dic != dic:
            self._tagger = UniDicTagger(dic)
        return self._tagger

    def info(self, dic: str | None = None, supplemented: bool = False) -> AnalyzerInfo:
        dic = dic or self.config.dic
        dver = None
        try:
            from .unidic import dic_version
            dver = dic_version(dic)
        except Exception:
            pass
        return AnalyzerInfo(analyzer="monaka", version=self.server_version, model=self.config.model, dic=dic,
                            dic_version=dver, note="fugashi-supplement" if supplemented else None)

    # --- キャッシュ ---
    def _key(self, tool: str, text: str, args: dict, info: AnalyzerInfo) -> str:
        raw = json.dumps([tool, text, args, info.key()], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    async def _call(self, tool: str, args: dict) -> Any:
        assert self.client is not None, "async with MonakaAnalyzer(...) の中で使ってください"
        return _structured(await self.client.call_tool(tool, args))

    # --- 解析 ---
    async def analyze(self, sents: list[SentenceIn], *, dic: str | None = None,
                      with_scores: bool = False, top_k: int = 3) -> list[Analysis]:
        """文を解析する。with_scores なら短単位ごとの長単位ラベルの確率も付ける（Monaka の analyze があるときだけ）"""
        dic = dic or self.config.dic
        native = "analyze" in self.tools
        info = self.info(dic, supplemented=not native)
        args = {"dic": dic, "with_scores": with_scores and native, "top_k": top_k if with_scores and native else 0}
        out: dict[int, Analysis] = {}
        todo: list[tuple[int, SentenceIn, str]] = []
        for i, s in enumerate(sents):
            key = self._key("analyze", s.text, args, info)
            hit = self.cache.get(key)
            if hit is not None:
                out[i] = Analysis.model_validate({**hit, "sentence_id": s.id})
            else:
                todo.append((i, s, key))
        if native:
            for b in range(0, len(todo), self.config.batch_size):
                part = todo[b:b + self.config.batch_size]
                res = await self._analyze_native([s for _, s, _ in part], dic, with_scores, top_k)
                for (i, _, key), a in zip(part, res):
                    out[i] = a
                    self.cache.put(key, "analyze", a.model_dump())
        else:
            for i, s, key in todo:
                a = await self._analyze_segment_luw(s, dic, info)
                out[i] = a
                self.cache.put(key, "analyze", a.model_dump())
        return [out[i] for i in range(len(sents))]

    @staticmethod
    def _info_from(ai: dict, dic: str) -> AnalyzerInfo:
        return AnalyzerInfo(analyzer="monaka", version=ai.get("monaka_version"), model=ai.get("model"),
                            dic=ai.get("dic", dic), dic_version=ai.get("dic_version"))

    @staticmethod
    def _analysis_from(res: dict, info: AnalyzerInfo, suws: list[Suw] | None = None) -> Analysis:
        return Analysis(sentence_id=res["id"], text=res["text"],
                        suw=suws if suws is not None else [Suw(**x) for x in res["suw"]],
                        luw=[Luw(**x) for x in res.get("luw", [])], bunsetsu_starts=res.get("bunsetsu_starts"),
                        luw_scores=[LuwScore(**x) for x in res["luw_scores"]] if res.get("luw_scores") else None,
                        analyzer=info)

    async def _analyze_native(self, sents: list[SentenceIn], dic: str, with_scores: bool, top_k: int) -> list[Analysis]:
        """Monaka の analyze（設計書 4.2。dev/annotation で追加）"""
        args: dict[str, Any] = {"sentences": [{"id": s.id, "text": s.text} for s in sents], "dic": dic, "bunsetsu": True}
        if with_scores:
            args.update(with_scores=True, top_k=top_k)
        r = await self._call("analyze", args)
        info = self._info_from(r.get("analyzer", {}), dic)
        by_id = {x["id"]: x for x in r["results"]}
        if len(by_id) != len(sents):
            raise AnalyzerError("analyze の結果の文数が合いません（文の ID が重複していないか確かめてください）")
        return [self._analysis_from(by_id[s.id], info) for s in sents]

    async def _analyze_segment_luw(self, sent: SentenceIn, dic: str, info: AnalyzerInfo) -> Analysis:
        """今の Monaka MCP（segment_luw）＋ fugashi の補い"""
        r = await self._call("segment_luw", {"text": sent.text, "dic": dic, "output_format": "json"})
        if len(r) != 1:
            raise AnalyzerError(f"Monaka が文を {len(r)} 文に分割しました（1文として渡しています）: {sent.text!r}")
        luws_raw = r[0]["luw"]
        m_suw = [t for l in luws_raw for t in l["suw"]]
        if self.config.supplement:
            suws = self._tagger_for(dic).tokenize(sent.text)
            if [s.surface for s in suws] != [t["text"] for t in m_suw]:
                raise AnalyzerError("fugashi の短単位が Monaka の短単位と一致しません（辞書の置き場所を確かめてください）")
        else:
            offs = attach_offsets(sent.text, [t["text"] for t in m_suw])
            suws = [Suw(start=a, end=b, surface=t["text"], lemma=t.get("lemma", ""), pos=t.get("pos", ""))
                    for t, (a, b) in zip(m_suw, offs)]
        luws, i = [], 0
        for l in luws_raw:
            n = len(l["suw"])
            luws.append(Luw(suw_from=i, suw_to=i + n, surface=l["text"], lemma=l.get("lemma"), pos=l.get("pos", "")))
            i += n
        check_suw_sequence(sent.text, suws)
        return Analysis(sentence_id=sent.id, text=sent.text, suw=suws, luw=luws, analyzer=info)

    async def nbest(self, sent: SentenceIn, *, n: int = 5, dic: str | None = None) -> list[ScoredAnalysis]:
        dic = dic or self.config.dic
        native = "suw_nbest" in self.tools
        if not native and not self.config.supplement:
            raise AnalyzerError("suw_nbest がありません")
        info = self.info(dic, supplemented=not native)
        key = self._key("nbest", sent.text, {"dic": dic, "n": n}, info)
        hit = self.cache.get(key)
        if hit is not None:
            return [ScoredAnalysis.model_validate(x) for x in hit["items"]]
        if native:
            r = await self._call("suw_nbest", {"sentence": {"id": sent.id, "text": sent.text}, "n": n, "dic": dic})
            # 順位が違っても、短単位のすべての項目が同じ解析が並ぶことがある（記法に出ない項目だけが違う）。そのまま返す
            items = [ScoredAnalysis(rank=x["rank"], cost=x.get("cost"), suw=[Suw(**s) for s in x["suw"]])
                     for x in r["results"]]
        else:
            items = [ScoredAnalysis(rank=i + 1, suw=a) for i, a in enumerate(self._tagger_for(dic).nbest(sent.text, n))]
        self.cache.put(key, "nbest", {"items": [x.model_dump() for x in items]})
        return items

    async def candidates(self, sent: SentenceIn, span: CharSpan, *, dic: str | None = None,
                         min_prob: float = 0.001) -> list[WordCandidate]:
        """文字範囲に重なるラティス上の語と周辺確率（設計書 4.4）。Monaka に suw_candidates がなければ空"""
        dic = dic or self.config.dic
        if "suw_candidates" not in self.tools:
            return []
        args = {"dic": dic, "start": span.start, "end": span.end, "min_prob": min_prob}
        info = self.info(dic)
        key = self._key("candidates", sent.text, args, info)
        hit = self.cache.get(key)
        if hit is None:
            r = await self._call("suw_candidates", {"sentence": {"id": sent.id, "text": sent.text}, **args})
            hit = {"items": r["candidates"]}
            self.cache.put(key, "candidates", hit)
        return [WordCandidate(**x) for x in hit["items"]]

    async def chunk(self, sent: SentenceIn, suws: list[Suw], *, dic: str | None = None,
                    with_scores: bool = False, top_k: int = 3) -> Analysis | None:
        """渡した短単位の列から長単位・文節を作り直す（設計書 4.5）。Monaka に chunk_suw がなければ None"""
        dic = dic or self.config.dic
        if "chunk_suw" not in self.tools:
            return None
        check_suw_sequence(sent.text, suws)
        args: dict[str, Any] = {"sentence": {"id": sent.id, "text": sent.text},
                                "suw": [s.model_dump(exclude={"start", "end", "unk"}) for s in suws], "dic": dic}
        if with_scores:
            args.update(with_scores=True, top_k=top_k)
        r = await self._call("chunk_suw", args)
        # 短単位は渡したものを使う（文字位置も MitzMame の側のもの）
        return self._analysis_from(r["results"][0], self._info_from(r.get("analyzer", {}), dic), suws=suws)
