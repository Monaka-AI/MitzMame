"""試行（作業依頼 2026-11-16）の判定用 Excel を、評価検討のデータセット（replay の JSON Lines）にする

対象は「食い違い一覧」の形の Excel（1_判定用_コア開発用_食い違い一覧.xlsx など）。各シートの1行が1箇所。

列（マニュアル 第1部 1.5）::

    A no / B 判定(1〜5) / C 正しい解析 / D 規定差の項目・メモ / E 前文脈 / F 対象 / G 後文脈 /
    H MeCab第1位 / I LLMの選択（見直し後） / J gold / K 誤りの類型 / L 同型の件数 / M 区分 /
    N 人手修正 / O file / P order / Q 末尾order / R 語数 / S 文頭order / T 旧判定 / U 旧メモ / V 元no /
    W 前文脈(全) / X 後文脈(全)

変換：
- 文：W ＋ F ＋ X。範囲は F の位置。
- 候補：H（MeCab の1位）、I、J の順で、同じ解析はまとめる。C（判定2の正しい解析）は候補に入れない
  （候補に正解がない箇所として、網羅率に数える）。
- 基準（baseline）：I（試行の見直しの結果）。区分（候補選択／規則層／未知語処理）は meta に残す。
- 判定：1 → I が正しい、2 → どちらも誤り（C が記法なら正しい解析）、3 → 規定差（I が現行の規程で正しい）、
  4 → J が正しい、5 → どちらも可、空 → 未判定。
  類型「差なし」（I と J が同じ）の行は、gold と一致したものとして I を正しいとする（meta.judgment_source=core_gold）。
- H・I・J のどれかの文字列が F と一致しない行（gold の境界が F より広いなど）は、候補を作り直せないので除き、理由を返す。
- 出どころ：file（例 BWJ_OC03_00915_c）から、BCCWJ のレジスターとサンプル ID を読み取り、source に入れる。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..core.notation import parse_suws, same_analysis

BCCWJ_REGISTERS = {
    "PB": ("出版サブコーパス", "書籍"), "PM": ("出版サブコーパス", "雑誌"), "PN": ("出版サブコーパス", "新聞"),
    "LB": ("図書館サブコーパス", "書籍"),
    "OB": ("特定目的サブコーパス", "ベストセラー"), "OC": ("特定目的サブコーパス", "Yahoo!知恵袋"),
    "OY": ("特定目的サブコーパス", "Yahoo!ブログ"), "OW": ("特定目的サブコーパス", "白書"),
    "OP": ("特定目的サブコーパス", "広報紙"), "OT": ("特定目的サブコーパス", "教科書"),
    "OL": ("特定目的サブコーパス", "法律"), "OM": ("特定目的サブコーパス", "国会会議録"),
    "OV": ("特定目的サブコーパス", "韻文"),
}
RE_FILE = re.compile(r"^(?P<prefix>[A-Z]+)_(?P<sample>(?P<reg>[A-Z]{2})[0-9A-Z]{2}_[0-9]{5})(?:_(?P<suffix>[A-Za-z0-9]+))?$")

COLS = ["no", "判定", "正しい解析", "メモ", "前文脈", "対象", "後文脈", "MeCab第1位", "LLMの選択", "gold",
        "誤りの類型", "同型の件数", "区分", "人手修正", "file", "order", "末尾order", "語数", "文頭order",
        "旧判定", "旧メモ", "元no", "前文脈(全)", "後文脈(全)"]


def bccwj_source(file: str, core: bool | None) -> dict:
    """BCCWJ のファイル名（DB の file 列）から、コーパス・レジスター・サンプル ID を読む"""
    m = RE_FILE.match(file or "")
    if not m:
        return {"corpus": "不明", "file": file}
    sub, reg = BCCWJ_REGISTERS.get(m["reg"], ("不明", "不明"))
    return {"corpus": "BCCWJ", "corpus_name": "現代日本語書き言葉均衡コーパス", "subcorpus": sub,
            "register_code": m["reg"], "register": reg, "sample_id": m["sample"], "file": file,
            "core": core, "file_suffix": m["suffix"]}


def split_of(document: str, test_ratio: float = 0.5) -> str:
    """文書単位で dev/test に分ける（文書名のハッシュで決まるので、何度変換しても同じ）"""
    h = int(hashlib.sha256(document.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_ratio else "dev"


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _notation_ok(text: str, target: str) -> bool:
    try:
        suws = parse_suws(text)
    except Exception:
        return False
    return bool(suws) and "".join(x.surface for x in suws) == target


def convert_row(r: dict, *, workbook: str, sheet: str, dataset: str, core: bool | None,
                classification: str, corpus_name: str) -> dict:
    target = _s(r["対象"])
    left, right = _s(r["前文脈(全)"]) or _s(r["前文脈"]).lstrip("…"), _s(r["後文脈(全)"]) or _s(r["後文脈"]).rstrip("…")
    text = left + target + right
    start, end = len(left), len(left) + len(target)
    h, i, j = _s(r["MeCab第1位"]), _s(r["LLMの選択"]), _s(r["gold"])

    for role, c in (("MeCab第1位", h), ("LLMの選択", i), ("gold", j)):
        got = "".join(x.surface for x in parse_suws(c))
        if got != target:
            # gold の境界が対象（F列）より広いなど。範囲の外の MeCab・LLM の解析は Excel にないので作り直せない
            raise ValueError(f"{role} の文字列 {got!r} が対象 {target!r} と一致しない（範囲が対象より広い）")
    cands: list[str] = []
    parsed: list = []
    for c in (h, i, j):
        p = parse_suws(c)
        if not any(same_analysis(p, q) for q in parsed):
            cands.append(c)
            parsed.append(p)

    def idx(c: str) -> int:
        p = parse_suws(c)
        return next(k for k, q in enumerate(parsed, 1) if same_analysis(p, q))

    code = _s(r["判定"])
    memo = _s(r["メモ"]) or None
    kind = _s(r["誤りの類型"])
    judgment: dict | None = None
    jsrc = "human"
    if code == "1":
        judgment = {"proposal_status": "correct", "current_status": "incorrect", "correct_analysis": i}
    elif code == "2":
        c = _s(r["正しい解析"])
        if _notation_ok(c, target):
            judgment = {"proposal_status": "incorrect", "current_status": "incorrect", "correct_analysis": c}
        else:
            judgment = {"proposal_status": "incorrect", "current_status": "incorrect"}
            memo = "; ".join(x for x in (f"正しい解析: {c}" if c else "", memo or "") if x) or None
    elif code == "3":
        judgment = {"proposal_status": "correct", "current_status": "rule_diff", "correct_analysis": i,
                    "rule_diff_item": memo}
    elif code == "4":
        judgment = {"proposal_status": "incorrect", "current_status": "correct", "correct_analysis": j}
    elif code == "5":
        judgment = {"proposal_status": "allowed", "current_status": "allowed", "acceptable": [i, j]}
    elif kind == "差なし":
        judgment = {"proposal_status": "correct", "current_status": "correct", "correct_analysis": j}
        jsrc = "core_gold"
    else:
        jsrc = None
    if judgment is not None:
        judgment["memo"] = memo

    file = _s(r["file"])
    src = bccwj_source(file, core)
    src["send_to_claude"] = classification == "public"
    no, orig = _s(r["no"]), _s(r["元no"]) or _s(r["no"])
    return {
        "item_id": f"{dataset}/{sheet}/{orig}",
        "corpus": corpus_name, "classification": classification,
        "document": file, "split": split_of(file),
        "sentence_key": f"{file}:{_s(r['文頭order']) or _s(r['order'])}",
        "text": text, "context_before": [], "context_after": [],
        "span": {"start": start, "end": end},
        "candidates": cands,
        "baseline": {"model": "trial-202611", "choice": idx(i), "prompt_version": "trial-202611"},
        "judgment": judgment,
        "source": src,
        "meta": {"workbook": workbook, "sheet": sheet, "no": no, "original_no": orig,
                 "judgment_code": code or None, "judgment_source": jsrc, "error_type": kind,
                 "same_type_count": _s(r["同型の件数"]), "change_source": _s(r["区分"]),
                 "order": _s(r["order"]), "end_order": _s(r["末尾order"]) or None,
                 "sentence_order": _s(r["文頭order"]), "core_gold": j, "mecab_rank1": h, "trial_choice": i,
                 "candidate_roles": {"mecab_rank1": idx(h), "trial_choice": idx(i), "core_gold": idx(j)}},
    }


def convert_workbook(path: Path, dataset: str, *, core: bool | None = None, classification: str = "internal",
                     corpus_name: str | None = None) -> tuple[list[dict], list[str]]:
    """判定用 Excel の各シート（凡例・集計を除く）を変換する。変換できない行は理由を返す"""
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    if core is None:
        core = "コア" in path.name and "非コア" not in path.name
    rows_out, errors = [], []
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        header = next(it, None)
        if not header or header[0] != "no":
            continue
        for k, row in enumerate(it, 2):
            if row[0] is None:
                continue
            r = dict(zip(COLS, row))
            try:
                src_corpus = corpus_name or ("BCCWJ-core" if core else "BCCWJ")
                rows_out.append(convert_row(r, workbook=path.name, sheet=ws.title, dataset=dataset, core=core,
                                            classification=classification, corpus_name=src_corpus))
            except Exception as e:  # 記法の崩れなど
                errors.append(f"{ws.title}!{k}: {e}")
    return rows_out, errors
