"""実行どうしの比べ合い（作業計画 P4d）

1つのデータセットについて、MeCab の1位のまま・基準（import の baseline）・review の実行を並べ、
判定のある箇所で採点して比べる。score.py の採点（gold_for・verdict）をそのまま使う。

- 正解率（Wilson の 95% 信頼区間）と無効の数
- 直すべき箇所の再現率・直さなくてよい箇所の副作用・変更の正解率
- 部分集合（例 extra.judgment_source=human）と内訳（例 doc.register、extra.error_type）
- 同じ箇所での比べ合い（片方だけ正しい箇所の数と、符号検定の p）
- 確信度・処理時間・プロンプトの長さ・MCP の呼び出し・引用された根拠

項目の指定（field）：``extra.X`` は flag.extra、``doc.X`` は document.meta、``split`` は document.split。
"""

from __future__ import annotations

import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from types import SimpleNamespace
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core import db as m
from ..reviewer.llm import reasoning_text
from .score import gold_for, verdict, wilson

RANK1 = "rank1"
BASELINE = "baseline"


def sign_test(plus: int, minus: int) -> float:
    """符号検定（両側）の p 値"""
    n = plus + minus
    if n == 0:
        return 1.0
    k = min(plus, minus)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def run_label(run: m.AnalysisRun) -> str:
    """実行の設定から短い名前を作る（モデル/プロンプト 根拠）"""
    st = run.settings or {}
    if st.get("evidence") == "none":
        ev = "根拠なし"
    else:
        rules = st.get("max_rules")
        rules = "規程" if rules is None else ("規程なし" if rules == 0 else f"規程{rules}")
        md = st.get("max_decisions")
        if md is None:
            dec = "判断:語の一致"
        elif md == 0:
            dec = "判断なし"
        else:
            dec = f"判断:{'類似' if st.get('similar_decisions') else '語の一致'}{md}"
        ev = f"{rules}・{dec}" + ("・目安" if st.get("guidelines") else "")
    return f"{run.model}/{run.prompt_version} {ev}" + ("・思考" if thinking_enabled(st.get("params") or {}) else "")


def thinking_enabled(params: dict) -> bool:
    """呼び出しの設定で、考える出力を有効にしたか（enable_thinking・thinking・reasoning_effort）"""
    body = params.get("extra_body") or {}
    kw = body.get("chat_template_kwargs") or params.get("chat_template_kwargs") or {}
    return bool(kw.get("enable_thinking") or kw.get("thinking") or params.get("reasoning_effort")
                or body.get("reasoning_effort"))


def field_value(key: str, flag: m.Flag, doc: m.Document) -> Any:
    if key == "split":
        return doc.split
    if key.startswith("extra."):
        return (flag.extra or {}).get(key[6:])
    if key.startswith("doc."):
        return (doc.meta or {}).get(key[4:])
    raise ValueError(f"項目は extra.X・doc.X・split のどれか: {key}")


@dataclass
class System:
    key: str                     # rank1|baseline|実行 ID
    label: str
    props: dict                  # flag_id → Proposal（らしきもの）
    run: m.AnalysisRun | None = None
    info: dict = field(default_factory=dict)


@dataclass
class Comparison:
    dataset: str
    systems: list[System]
    items: list[uuid.UUID]                          # 判定のある箇所
    subsets: dict[str, list[uuid.UUID]]             # 名前 → 箇所（「全体」を含む）
    breakdowns: dict[str, dict[Any, list[uuid.UUID]]]
    gold: dict
    pairs: list[tuple[str, str]]

    # --- 採点 ---
    def verdict(self, sys: System, fid: uuid.UUID) -> str:
        p = sys.props.get(fid)
        if p is None:
            return "missing"
        return verdict(p.choice, p.valid, self.gold[fid])

    def rate(self, sys: System, fids: list) -> dict:
        c = Counter(self.verdict(sys, f) for f in fids)
        k, n = c["correct"], c["correct"] + c["incorrect"]
        ci = wilson(k, n)
        return {"k": k, "n": n, "rate": k / n if n else None, "ci95": ci, "invalid": c["invalid"],
                "missing": c["missing"], "pending": c["pending"]}

    def changes(self, sys: System, fids: list) -> dict:
        need = [f for f in fids if self.gold[f].choice is not None and not self.gold[f].accepts(1)]
        keep = [f for f in fids if self.gold[f].choice is not None and self.gold[f].accepts(1)]
        has = lambda f: f in sys.props and sys.props[f].choice is not None and sys.props[f].valid
        fixed = sum(1 for f in need if has(f) and self.gold[f].accepts(sys.props[f].choice))
        harm = sum(1 for f in keep if has(f) and not self.gold[f].accepts(sys.props[f].choice))
        changed = [f for f in fids if has(f) and sys.props[f].choice != 1]
        right = sum(1 for f in changed if self.verdict(sys, f) == "correct")
        judged = sum(1 for f in changed if self.verdict(sys, f) in ("correct", "incorrect"))
        return {"recall": (fixed, len(need)), "harm": (harm, len(keep)), "changed": len(changed),
                "precision": (right, judged)}

    def paired(self, a: System, b: System) -> dict:
        fids = [f for f in self.items if f in a.props and f in b.props]
        ok = lambda s, f: self.verdict(s, f) == "correct"
        plus = sum(1 for f in fids if ok(a, f) and not ok(b, f))
        minus = sum(1 for f in fids if ok(b, f) and not ok(a, f))
        return {"items": len(fids), "plus": plus, "minus": minus, "p": sign_test(plus, minus)}

    def confidence(self, sys: System) -> dict:
        by: dict[str, list] = defaultdict(list)
        for f in self.items:
            p = sys.props.get(f)
            if p is not None and p.valid:
                by[p.confidence or "none"].append(f)
        return {k: self.rate(sys, v) for k, v in sorted(by.items())}


def build(s: Session, dataset: str, runs: list[str] | None = None, subsets: dict[str, str] | None = None,
          by: list[str] | None = None, labels: dict[str, str] | None = None, include_partial: bool = False,
          pairs: list[tuple[str, str]] | None = None) -> Comparison:
    """比べ合いを組み立てる

    runs: review の実行 ID（省略時はデータセットの review の実行すべて。判定のある箇所を全部流したものだけ）
    subsets: 名前 → 「項目=値」。「,」で区切ると、すべてを満たすもの（例 {"人の判定": "extra.judgment_source=human"}）
    by: 内訳の項目（例 ["doc.register", "extra.error_type"]）
    labels: 実行 ID（rank1・baseline も可） → 表示名
    pairs: 同じ箇所で比べる組（キーは rank1・baseline・実行 ID の先頭 8 文字以上）。省略時は review の実行どうしすべてと、各実行と基準
    """
    labels = labels or {}
    src = s.scalar(select(m.AnalysisRun).where(m.AnalysisRun.kind.in_(["import", "detect"]), m.AnalysisRun.name == dataset)
                   .order_by(m.AnalysisRun.started_at.desc()).limit(1))
    if src is None:
        raise ValueError(f"データセット {dataset} がありません")
    flags = {f.id: f for f in s.scalars(select(m.Flag).where(m.Flag.run_id == src.id))}
    decisions: dict = {}
    for d in s.scalars(select(m.Decision).where(m.Decision.flag_id.in_(list(flags))).order_by(m.Decision.at)):
        decisions[d.flag_id] = d
    base = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == src.id))}
    gold = {fid: gold_for(flags[fid], base.get(fid), decisions.get(fid)) for fid in flags}
    items = [fid for fid in flags if fid in decisions]
    docs = {}
    for fid in flags:
        sent = s.get(m.Sentence, flags[fid].sentence_id)
        docs[fid] = s.get(m.Document, sent.document_id)

    systems = [System(RANK1, labels.get(RANK1, "MeCab の1位のまま"),
                      {f: SimpleNamespace(choice=1, valid=True, confidence=None, abstain=False, evidence=[], error=None)
                       for f in flags})]
    if base:
        systems.append(System(BASELINE, labels.get(BASELINE, f"基準（{src.model or 'baseline'}）"), base, src))

    q = select(m.AnalysisRun).where(m.AnalysisRun.kind == "review", m.AnalysisRun.name == dataset)
    if runs:
        q = q.where(m.AnalysisRun.id.in_([uuid.UUID(r) for r in runs]))
    for run in s.scalars(q.order_by(m.AnalysisRun.started_at)):
        props = {p.flag_id: p for p in s.scalars(select(m.Proposal).where(m.Proposal.run_id == run.id))}
        if not runs and not include_partial and not all(f in props for f in items):
            continue
        calls = s.scalars(select(m.LlmCall).where(m.LlmCall.run_id == run.id)).all()
        usage = [((c.response or {}).get("usage") or {}) for c in calls]
        toks = [u.get("prompt_tokens") or 0 for u in usage]
        outs = [u.get("completion_tokens") or 0 for u in usage]
        thinks = [len(reasoning_text(c.response or {})) for c in calls]
        mcp = Counter(c.tool for c in s.scalars(select(m.McpCall).where(m.McpCall.run_id == str(run.id))))
        with_rules = sum(1 for c in calls if "[rule:" in (c.request or {}).get("messages", [{}])[-1].get("content", ""))
        with_dec = sum(1 for c in calls if "[decision:" in (c.request or {}).get("messages", [{}])[-1].get("content", ""))
        cited = Counter(e for p in props.values() for e in (p.evidence or []))
        warnings = Counter((p.error or "").split(":")[0] for p in props.values() if p.error)
        info = {"calls": len(calls), "errors": sum(1 for c in calls if c.error),
                "sec_per_item": sum(c.elapsed_ms or 0 for c in calls) / max(1, len(calls)) / 1000,
                "prompt_tokens": sum(toks) / max(1, len(toks)), "completion_tokens": sum(outs) / max(1, len(outs)),
                "thinking_chars": sum(thinks) / max(1, len(thinks)), "mcp_calls": dict(mcp),
                "with_rules": with_rules, "with_decisions": with_dec, "cited": cited, "warnings": dict(warnings)}
        key = str(run.id)
        systems.append(System(key, labels.get(key, run_label(run)), props, run, info))

    subs: dict[str, list] = {"全体": items}
    for name, cond in (subsets or {}).items():
        conds = [c.partition("=")[::2] for c in cond.split(",")]  # 「,」で区切ると、すべてを満たすもの
        subs[name] = [f for f in items if all(str(field_value(k, flags[f], docs[f])) == v for k, v in conds)]
    brk: dict[str, dict] = {}
    for key in by or []:
        groups: dict[Any, list] = defaultdict(list)
        for f in items:
            groups[field_value(key, flags[f], docs[f])].append(f)
        brk[key] = dict(sorted(groups.items(), key=lambda kv: str(kv[0])))

    def find(k: str) -> str:
        hit = [x.key for x in systems if x.key == k or (len(k) >= 8 and x.key.startswith(k))]
        if len(hit) != 1:
            raise ValueError(f"比べる実行が特定できません: {k}")
        return hit[0]

    if pairs is None:
        reviews = [x.key for x in systems if x.key not in (RANK1, BASELINE)]
        pairs = [(b, a) for a, b in combinations(reviews, 2)]
        if base:
            pairs += [(r, BASELINE) for r in reviews]
    else:
        pairs = [(find(a), find(b)) for a, b in pairs]
    return Comparison(dataset, systems, items, subs, brk, gold, pairs)


# --- 書き出し ---

def _pct(r: dict) -> str:
    if not r["n"]:
        return "-"
    lo, hi = r["ci95"]
    return f"{r['rate']:.0%}（{r['k']}/{r['n']}、{lo:.0%}〜{hi:.0%}）"


def _frac(t: tuple[int, int]) -> str:
    return f"{t[0]}/{t[1]}（{t[0] / t[1]:.0%}）" if t[1] else "-"


def to_markdown(c: Comparison, top_cited: int = 10) -> str:
    sysname = {x.key: x.label for x in c.systems}
    out = [f"# 実行の比べ合い：{c.dataset}", "",
           f"判定のある箇所 {len(c.items)}。正解率の括弧は（正しい/採点できた、95% 信頼区間）。", ""]

    out += ["## 正解率", "", "| 構成 | " + " | ".join(f"{k}（{len(v)}）" for k, v in c.subsets.items()) + " | 無効 |",
            "|---|" + "---|" * (len(c.subsets) + 1)]
    for x in c.systems:
        rs = [c.rate(x, v) for v in c.subsets.values()]
        out.append(f"| {x.label} | " + " | ".join(_pct(r) for r in rs) + f" | {rs[0]['invalid']} |")

    out += ["", "## 直すべき箇所・直さなくてよい箇所", "",
            "再現率＝候補1が誤りの箇所を正しく直した割合。副作用＝候補1が正しい箇所を、誤りに変えた数（「どちらも可」のもう一方に変えたのは数えない）。"
            "変更の正解率＝候補1から変えた箇所のうち、変えた先が正しかった割合。", "",
            "| 構成 | 再現率 | 副作用 | 変えた | 変更の正解率 |", "|---|---|---|---|---|"]
    for x in c.systems:
        if x.key == RANK1:
            continue
        ch = c.changes(x, c.items)
        out.append(f"| {x.label} | {_frac(ch['recall'])} | {ch['harm'][0]}/{ch['harm'][1]} | {ch['changed']} | {_frac(ch['precision'])} |")

    if c.pairs:
        out += ["", "## 同じ箇所での比べ合い", "", "＋＝左だけ正しい箇所、−＝右だけ正しい箇所。p は符号検定（両側）。", "",
                "| 左 | 右 | ＋ | − | p |", "|---|---|---|---|---|"]
        byk = {x.key: x for x in c.systems}
        for a, b in c.pairs:
            r = c.paired(byk[a], byk[b])
            p = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
            out.append(f"| {sysname[a]} | {sysname[b]} | {r['plus']} | {r['minus']} | {p} |")

    for key, groups in c.breakdowns.items():
        out += ["", f"## 内訳：{key}", "", "| 構成 | " + " | ".join(f"{g}（{len(v)}）" for g, v in groups.items()) + " |",
                "|---|" + "---|" * len(groups)]
        for x in c.systems:
            out.append(f"| {x.label} | " + " | ".join(
                (lambda r: f"{r['rate']:.0%}（{r['k']}/{r['n']}）" if r["n"] else "-")(c.rate(x, v)) for v in groups.values()) + " |")

    reviews = [x for x in c.systems if x.run is not None and x.key != BASELINE]
    if reviews:
        out += ["", "## 確信度", "", "| 構成 | 確信度ごとの正解率 |", "|---|---|"]
        for x in reviews:
            conf = c.confidence(x)
            out.append(f"| {x.label} | " + "、".join(f"{k} {_pct(r)}" for k, r in conf.items()) + " |")
        out += ["", "## 実行の情報", "",
                "| 構成 | 実行 ID | プロンプト | 呼び出し | エラー | 1箇所あたりの応答時間（秒） | プロンプトのトークン | 出力のトークン | 考えた文字数 | 規程を渡した | 判断を渡した | MCP の呼び出し | 警告 |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in reviews:
            i = x.info
            mcp = "、".join(f"{k} {v}" for k, v in sorted(i["mcp_calls"].items())) or "-"
            warn = "、".join(f"{k} {v}" for k, v in i["warnings"].items()) or "-"
            out.append(f"| {x.label} | `{x.key}` | {x.run.prompt_version} | {i['calls']} | {i['errors']} | {i['sec_per_item']:.1f} | "
                       f"{i['prompt_tokens']:.0f} | {i['completion_tokens']:.0f} | {i['thinking_chars']:.0f} | {i['with_rules']} | {i['with_decisions']} | {mcp} | {warn} |")
        if top_cited:
            out += ["", "## よく引用された根拠", ""]
            for x in reviews:
                if not x.info["cited"]:
                    continue
                out += [f"**{x.label}**（引用 {sum(x.info['cited'].values())}）", ""]
                out += [f"- {n}　`{e}`" for e, n in x.info["cited"].most_common(top_cited)]
                out.append("")
    return "\n".join(out).rstrip() + "\n"


def to_dict(c: Comparison) -> dict:
    def r(d: dict) -> dict:
        return {**d, "ci95": list(d["ci95"]) if d["ci95"] else None}
    return {
        "dataset": c.dataset, "items": len(c.items),
        "systems": [{
            "key": x.key, "label": x.label,
            "accuracy": {k: r(c.rate(x, v)) for k, v in c.subsets.items()},
            "changes": c.changes(x, c.items),
            "breakdowns": {key: {str(g): r(c.rate(x, v)) for g, v in groups.items()} for key, groups in c.breakdowns.items()},
            "confidence": {k: r(v) for k, v in c.confidence(x).items()} if x.run is not None else None,
            "info": {**x.info, "cited": dict(x.info["cited"])} if x.info else None,
        } for x in c.systems],
        "pairs": [{"left": a, "right": b, **c.paired(*[next(x for x in c.systems if x.key == k) for k in (a, b)])}
                  for a, b in c.pairs],
    }
