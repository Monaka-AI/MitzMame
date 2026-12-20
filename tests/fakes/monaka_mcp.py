"""偽の Monaka MCP（CI で本物の Monaka を使わないため。MCP 設計書 8章）

- ``make_current()``：今の Monaka MCP と同じツール（segment_luw などが JSON の文字列を返す）
- ``make_native()``：Monaka の dev/annotation で追加されたツール（analyze・suw_nbest・suw_candidates・chunk_suw）も持つ。
  形は monaka/mcpserver.py（ee794f7）の AnalyzeResult・NbestResult・CandidatesResult に合わせる

短単位は決まった小さな辞書で作る（fugashi・UniDic を使わない）。長単位は、名詞の連続を1つにまとめる。
"""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

# 表層 → (語彙素, 語彙素読み, 品詞, 活用型, 活用形)
LEX = {
    "外": ("外", "ソト", "名詞-普通名詞-一般", None, None),
    "に": ("に", "ニ", "助詞-格助詞", None, None),
    "出": ("出る", "デル", "動詞-一般", "下一段-ダ行", "未然形-一般"),
    "ない": ("ない", "ナイ", "助動詞", "助動詞-ナイ", "終止形-一般"),
    "で": ("て", "テ", "助詞-接続助詞", None, None),
    "待つ": ("待つ", "マツ", "動詞-一般", "五段-タ行", "終止形-一般"),
    "国立": ("国立", "コクリツ", "名詞-普通名詞-一般", None, None),
    "国語": ("国語", "コクゴ", "名詞-普通名詞-一般", None, None),
    "研究": ("研究", "ケンキュウ", "名詞-普通名詞-サ変可能", None, None),
    "所": ("所", "ショ", "接尾辞-名詞的-一般", None, None),
    "へ": ("へ", "ヘ", "助詞-格助詞", None, None),
    "行く": ("行く", "イク", "動詞-非自立可能", "五段-カ行", "終止形-一般"),
    "。": ("。", "", "補助記号-句点", None, None),
}
# 2位以下の候補（N-best 用）
ALT = {"で": [("で", "デ", "助詞-接続助詞", None, None), ("だ", "ダ", "助動詞", "助動詞-ダ", "連用形-一般")]}


def tokenize(text: str) -> list[dict]:
    out, i = [], 0
    keys = sorted(LEX, key=len, reverse=True)
    while i < len(text):
        for k in keys:
            if text.startswith(k, i):
                out.append(_suw(k, i, LEX[k]))
                i += len(k)
                break
        else:
            out.append(_suw(text[i], i, (text[i], "", "名詞-普通名詞-一般", None, None)))
            i += 1
    return out


def _suw(surface: str, start: int, e) -> dict:
    return {"start": start, "end": start + len(surface), "surface": surface, "lemma": e[0], "lemma_reading": e[1],
            "pos": e[2], "ctype": e[3], "cform": e[4], "reading": e[1] or None, "pron": e[1] or None,
            "goshu": None, "orth_base": surface, "unk": False}


def chunk(suws: list[dict]) -> list[dict]:
    luws, i = [], 0
    while i < len(suws):
        j = i + 1
        while (suws[i]["pos"].startswith("名詞") and j < len(suws)
               and (suws[j]["pos"].startswith("名詞") or suws[j]["pos"].startswith("接尾辞-名詞的"))):
            j += 1
        part = suws[i:j]
        luws.append({"suw_from": i, "suw_to": j, "start": part[0]["start"], "end": part[-1]["end"], "surface": "".join(s["surface"] for s in part),
                     "lemma": "".join(s["lemma"] for s in part), "lemma_reading": None, "pos": part[0]["pos"],
                     "ctype": part[-1]["ctype"], "cform": part[-1]["cform"]})
        i = j
    return luws


def split(text: str) -> list[str]:
    """今の Monaka と同じく「。」で文に分ける"""
    out, buf = [], ""
    for c in text:
        buf += c
        if c in "。！？":
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return out


def make_current() -> MCPServer:
    mcp = MCPServer("monaka", version="0.0.0-fake")

    @mcp.tool()
    async def segment_luw(text: str, dic: str = "gendai", output_format: str = "text") -> str:
        res = []
        for sent in split(text):
            suws = tokenize(sent)
            res.append({"sentence": sent, "luw": [
                {"text": l["surface"], "pos": l["pos"], "lemma": l["lemma"],
                 "suw": [{"text": s["surface"], "pos": s["pos"], "lemma": s["lemma"]} for s in suws[l["suw_from"]:l["suw_to"]]]}
                for l in chunk(suws)]})
        return json.dumps(res, ensure_ascii=False)

    @mcp.tool()
    def list_dictionaries() -> str:
        return json.dumps([{"name": "gendai", "description": "現代書き言葉", "installed": True}], ensure_ascii=False)

    return mcp


def _scores(suws: list[dict], luws: list[dict], top_k: int) -> list[dict]:
    starts = {l["suw_from"] for l in luws}
    out = []
    for i, x in enumerate(suws):
        p = 0.95 if i in starts else 0.05
        if x["surface"] == "所":  # 長単位の境界が揺れる例
            p = 0.4
        out.append({"suw": i, "luw_start_prob": p, "bunsetsu_start_prob": p,
                    "labels": [{"label": "B" if p >= 0.5 else "I", "prob": max(p, 1 - p)}][:top_k]})
    return out


def make_native() -> MCPServer:
    mcp = make_current()
    info = {"monaka_version": "0.0.0-fake", "model": "fake", "dic": "gendai", "dic_version": "fake-1"}
    calls: list[tuple[str, int]] = []
    mcp.calls = calls  # テストで呼び出しを数える

    def result(sid: str, text: str, suws: list[dict], with_scores: bool, top_k: int) -> dict:
        luws = chunk(suws)
        return {"id": sid, "text": text, "suw": suws, "luw": luws, "bunsetsu_starts": [l["suw_from"] for l in luws],
                "luw_scores": _scores(suws, luws, top_k) if with_scores else None}

    @mcp.tool()
    async def analyze(sentences: list[dict] | None = None, text: str | None = None, dic: str = "gendai",
                      bunsetsu: bool = True, with_scores: bool = False, top_k: int = 3) -> dict:
        calls.append(("analyze", len(sentences or [])))
        return {"analyzer": info, "results": [result(s["id"], s["text"], tokenize(s["text"]), with_scores, top_k)
                                              for s in sentences or []]}

    @mcp.tool()
    async def suw_nbest(sentence: dict, n: int = 5, dic: str = "gendai") -> dict:
        base = tokenize(sentence["text"])
        results = [{"rank": 1, "cost": 0, "suw": base}]
        for k, s in enumerate(base):
            for alt in ALT.get(s["surface"], []):
                if len(results) >= n:
                    break
                alt_seq = [dict(x) for x in base]
                alt_seq[k] = _suw(s["surface"], s["start"], alt)
                results.append({"rank": len(results) + 1, "cost": 100 * len(results), "suw": alt_seq})
        return {"analyzer": info, "id": sentence["id"], "text": sentence["text"], "results": results}

    @mcp.tool()
    async def suw_candidates(sentence: dict, start: int = 0, end: int | None = None, dic: str = "gendai",
                             min_prob: float = 0.001) -> dict:
        text = sentence["text"]
        e = len(text) if end is None else end
        cands = []
        for s in tokenize(text):
            if s["start"] < e and start < s["end"]:
                cands.append({**s, "marginal_prob": 0.8 if ALT.get(s["surface"]) else 1.0, "best": True})
                for alt in ALT.get(s["surface"], []):
                    cands.append({**_suw(s["surface"], s["start"], alt), "marginal_prob": 0.1, "best": False})
        cands = [c for c in cands if c["marginal_prob"] >= min_prob]
        return {"analyzer": info, "id": sentence["id"], "text": text, "start": start, "end": e, "candidates": cands}

    @mcp.tool()
    async def chunk_suw(sentence: dict, suw: list[dict], dic: str = "gendai", bunsetsu: bool = True,
                        with_scores: bool = False, top_k: int = 3) -> dict:
        text, pos, suws = sentence["text"], 0, []
        for x in suw:
            if not text.startswith(x["surface"], pos):
                raise ValueError("短単位をつなげたものが文と一致しません")
            suws.append({**_suw(x["surface"], pos, (x.get("lemma") or x["surface"], x.get("lemma_reading") or "",
                                                    x["pos"], x.get("ctype"), x.get("cform")))})
            pos += len(x["surface"])
        return {"analyzer": info, "results": [result(sentence["id"], text, suws, with_scores, top_k)]}

    return mcp
