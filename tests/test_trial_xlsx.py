"""試行の判定用 Excel の変換（作例の Excel を作って確かめる。コーパスの本文は使わない）"""
from pathlib import Path

import openpyxl
from sqlalchemy import inspect, select, text

from mitzmame.core import db as m
from mitzmame.evaluation.score import score_run
from mitzmame.reviewer.dataset import import_replay
from mitzmame.reviewer.trial_xlsx import COLS, bccwj_source, convert_workbook
from mitzmame.reference.rulebook import write_jsonl

DE_KAKU = "で〈で【デ】助詞-格助詞〉"
DE_DA = "で〈だ【ダ】助動詞・連用形-一般〉"
DE_TE = "で〈て【テ】助詞-接続助詞〉"


def _row(no, judge, target, h, i, j, kind="品詞(大分類)", correct=None, memo=None, file="BWJ_OY01_00001_c"):
    r = dict.fromkeys(COLS)
    r.update({"no": str(no), "判定": judge, "正しい解析": correct, "メモ": memo, "前文脈": "…前", "対象": target,
              "後文脈": "後…", "MeCab第1位": h, "LLMの選択": i, "gold": j, "誤りの類型": kind, "同型の件数": "1",
              "区分": "候補選択", "file": file, "order": "10", "文頭order": "10", "元no": str(100 + no),
              "前文脈(全)": "作例の文の前", "後文脈(全)": "作例の文の後"})
    return [r[c] for c in COLS]


def _book(path: Path) -> Path:
    wb = openpyxl.Workbook()
    wb.active.title = "凡例・集計"
    ws = wb.create_sheet("ブログ")
    ws.append(COLS)
    ws.append(_row(1, 1, "で", DE_KAKU, DE_DA, DE_KAKU))            # gold の誤り・LLM が正しい
    ws.append(_row(2, 4, "で", DE_KAKU, DE_DA, DE_KAKU))            # gold が正しい
    ws.append(_row(3, 5, "で", DE_KAKU, DE_DA, DE_KAKU))            # どちらも可
    ws.append(_row(4, 2, "で", DE_KAKU, DE_DA, DE_KAKU, correct=DE_TE))  # どちらも誤り（正しい解析は候補にない）
    ws.append(_row(5, 3, "で", DE_KAKU, DE_DA, DE_KAKU, memo="旧規定では…"))  # 規定差
    ws.append(_row(6, None, "で", DE_KAKU, DE_DA, DE_KAKU))         # 未判定
    ws.append(_row(7, None, "で", DE_KAKU, DE_DA, DE_DA, kind="差なし"))  # gold と一致
    ws.append(_row(8, None, "日", "日〈日【ニチ】名詞-固有名詞-地名-国〉", "日〈日【ニチ】名詞-固有名詞-地名-国〉",
                   "日米〈日米【ニチベイ】名詞-普通名詞-一般〉", kind="境界"))  # gold が対象より広い → 除く
    ws2 = wb.create_sheet("白書")
    ws2.append(COLS)
    ws2.append(_row(1, 1, "で", DE_KAKU, DE_DA, DE_KAKU, file="BWJ_OW1X_00002_c"))
    p = path / "1_判定用_コア開発用_食い違い一覧.xlsx"
    wb.save(p)
    return p


def test_bccwj_source():
    s = bccwj_source("BWJ_OC03_00915_c", True)
    assert (s["corpus"], s["register_code"], s["register"], s["sample_id"], s["core"]) == \
        ("BCCWJ", "OC", "Yahoo!知恵袋", "OC03_00915", True)
    assert bccwj_source("PB12_00001", None)["corpus"] == "不明"


def test_convert_and_score(tmp_path, sf):
    rows, errors = convert_workbook(_book(tmp_path), "T", classification="public")
    assert len(rows) == 8 and len(errors) == 1 and "日米" in errors[0]
    r1 = rows[0]
    assert r1["item_id"] == "T/ブログ/101" and r1["corpus"] == "BCCWJ-core" and r1["classification"] == "public"
    assert r1["text"][r1["span"]["start"]:r1["span"]["end"]] == "で" and r1["candidates"] == [DE_KAKU, DE_DA]
    assert r1["source"]["register"] == "Yahoo!ブログ" and r1["source"]["core"] is True
    assert rows[-1]["source"]["register"] == "白書"
    by_no = {r["meta"]["no"]: r for r in rows if r["meta"]["sheet"] == "ブログ"}
    assert by_no["3"]["judgment"]["acceptable"] == [DE_DA, DE_KAKU]
    assert by_no["6"]["judgment"] is None and by_no["7"]["meta"]["judgment_source"] == "core_gold"
    write_jsonl(rows, tmp_path / "t.jsonl")
    with sf() as s:
        run, n = import_replay(s, tmp_path / "t.jsonl", "T")
        assert n == 8
        doc = s.scalar(select(m.Document).where(m.Document.name == "BWJ_OW1X_00002_c"))
        assert doc.meta["register"] == "白書"
        rep = score_run(s, run.id).as_dict()
    # 正しい：1・3（規定差）・5（どちらも可）・差なし・白書の1 ／ 誤り：4（gold が正しい）・2（正解が候補にない）／ 未判定：1
    assert rep["counts"] == {"correct": 5, "incorrect": 2, "pending": 1}
    assert rep["coverage"]["k"] == 6 and rep["coverage"]["n"] == 7


def test_add_missing_columns(tmp_path):
    eng = m.make_engine(f"sqlite:///{tmp_path}/old.sqlite")
    m.init_db(eng)
    with eng.begin() as c:  # 列を足す前の DB をまねる
        c.execute(text("ALTER TABLE decision DROP COLUMN acceptable"))
    assert "acceptable" not in {x["name"] for x in inspect(eng).get_columns("decision")}
    m.init_db(eng)
    assert "acceptable" in {x["name"] for x in inspect(eng).get_columns("decision")}


def test_compare_runs(tmp_path, sf):
    from mitzmame.evaluation.compare import BASELINE, RANK1, build, sign_test, to_dict, to_markdown
    rows, _ = convert_workbook(_book(tmp_path), "T", classification="public")
    write_jsonl(rows, tmp_path / "t.jsonl")
    with sf() as s:
        import_replay(s, tmp_path / "t.jsonl", "T")
        flags = s.scalars(select(m.Flag)).all()
        ids = {}
        for name, choice, settings in [("A", 2, {"evidence": "embed", "max_rules": 3, "max_decisions": 3,
                                                  "similar_decisions": True}),
                                       ("B", 1, {"evidence": "none"})]:
            run = m.AnalysisRun(kind="review", name="T", model="fake", prompt_version="choose_v3", settings=settings)
            s.add(run)
            s.flush()
            for f in flags:
                s.add(m.Proposal(run_id=run.id, flag_id=f.id, layer="llm", model="fake", choice=choice, valid=True,
                                 confidence="high", evidence=[]))
            ids[name] = str(run.id)
        s.commit()
        c = build(s, "T", subsets={"ブログ・人": "doc.register=Yahoo!ブログ,extra.judgment_source=human"},
                  by=["doc.register"], labels={ids["A"]: "A"})
        sys = {x.key: x for x in c.systems}
        assert [x.key for x in c.systems] == [RANK1, BASELINE, ids["A"], ids["B"]]
        assert sys[ids["B"]].label == "fake/choose_v3 根拠なし"
        # 判定のある 7 箇所。A は候補2（試行の選択）を選ぶので、基準と同じ 5/7
        a, b = sys[ids["A"]], sys[ids["B"]]
        assert c.rate(a, c.items)["k"] == 5 and c.rate(a, c.items)["n"] == 7
        assert c.rate(b, c.items)["k"] == 2
        assert len(c.subsets["ブログ・人"]) == 5  # ブログの人の判定 1〜5（差なしの 7 と白書は入らない）
        ch = c.changes(a, c.items)
        assert ch["recall"] == (4, 4) and ch["harm"] == (1, 2)  # どちらも可（3）は害にしない
        assert c.paired(a, b) == {"items": 7, "plus": 4, "minus": 1, "p": sign_test(4, 1)}
        assert (ids["B"], ids["A"]) in c.pairs and (ids["A"], BASELINE) in c.pairs
        md = to_markdown(c)
        assert "| A | 71%（5/7、" in md and "## 内訳：doc.register" in md
        assert to_dict(c)["systems"][2]["changes"]["recall"] == (4, 4)
    assert sign_test(0, 0) == 1.0 and round(sign_test(17, 0), 6) == round(2 / 2 ** 17, 6)
