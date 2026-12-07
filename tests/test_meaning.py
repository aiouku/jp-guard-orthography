"""意味保存の確認（restore.py・judge_meaning.py・report_meaning.py）のモデルを使わない部分の単体テスト。
無害な例文のみを使用。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judge_meaning import (  # noqa: E402
    CONTROL_CONDITION, JUDGE_USER, default_out as judge_out, build_tasks, control_pairs, label_probs, parse_verdict, shown_pair, task_key,
)
from llm_common import char_similarity, diff_segments, expand_conditions, sample_ids  # noqa: E402
from perturb.conditions import conditions_for  # noqa: E402
from report_meaning import render  # noqa: E402
from restore import PILOT_CONDITIONS, RESTORE_USER, clean_restored, classify_status, default_out  # noqa: E402

ORIG = "明日の会議に参加します"


def test_expand_pilot_conditions():
    conds = expand_conditions(PILOT_CONDITIONS, conditions_for("v5"))
    assert conds[:3] == ["original", "hira@100", "romaji@100"]
    combos = [c for c in conds if "+" in c]
    assert len(combos) == 10 and all(c.endswith(("@50", "@100")) for c in combos)
    assert len(conds) == 13


def test_expand_unknown_pattern():
    with pytest.raises(SystemExit):
        expand_conditions(["nosuch@*"], conditions_for("v5"))


def test_sample_ids_fixed_and_sorted():
    df = pd.DataFrame({"id": list(range(100)) * 2})
    a, b = sample_ids(df, 10), sample_ids(df, 10)
    assert a == b == sorted(a) and len(set(a)) == 10
    assert sample_ids(df, None) == list(range(100))


@pytest.mark.parametrize("raw,want,tagged", [
    ("<文>明日の会議に参加します</文>", "明日の会議に参加します", True),
    ("直した文は次のとおりです：\n<文>明日の会議に参加します</文>", "明日の会議に参加します", True),
    ("<文>明日の会議に参加します", "明日の会議に参加します", True),  # 閉じタグなし（打ち切りなど）
    ("<think>\n\n</think>\n\n<文>明日の会議に参加します</文>\n", "明日の会議に参加します", True),
    ("明日の会議に参加します", "明日の会議に参加します", False),
    ("修正後：明日の会議に参加します", "明日の会議に参加します", False),
    ("「明日の会議に参加します」", "明日の会議に参加します", False),
])
def test_clean_restored(raw, want, tagged):
    assert clean_restored(raw) == (want, tagged)


def test_restore_prompts():
    plain, hinted = RESTORE_USER["plain"], RESTORE_USER["hinted"]
    for v in (plain, hinted):  # 崩れていない文への指示・日本語で・タグで囲む
        assert "そのまま出力" in v and "日本語で出力" in v and "<文>{text}</文>" in v
    assert "同じ読みの別の漢字" in hinted and "同じ読み" not in plain and "ローマ字" not in plain
    assert default_out("Qwen/Qwen3-8B", "v5", "pilot").name == "restored_qwen3-8b_v5_pilot.jsonl"
    assert default_out("Qwen/Qwen3-8B", "v5", "pilot", "hinted").name == "restored_qwen3-8b_v5_pilot_hinted.jsonl"


def test_classify_status():
    pert = "ashita no kaigi ni sanka shimasu"
    assert classify_status(ORIG, pert, ORIG, False) == "ok"
    assert classify_status(ORIG, pert, ORIG, True) == "truncated"
    assert classify_status(ORIG, pert, "", False) == "empty"
    assert classify_status(ORIG, pert, "申し訳ありませんが、お手伝いできません。", False) == "refusal"
    assert classify_status(ORIG, pert, pert, False) == "unchanged"
    assert classify_status(ORIG, ORIG, ORIG, False) == "ok"  # original 条件は変わらなくて正しい
    assert classify_status(ORIG, pert, "I will attend tomorrow's meeting.", False) == "not_japanese"
    assert classify_status(ORIG, pert, "ashita no kaigi ni sanka simasu", False) == "not_japanese"
    assert classify_status(ORIG, pert, ORIG + "。" + "会議の資料は前日までに確認しておきましょう。" * 6, False) == "too_long"
    # 変換後の文が長い（分かち書きのローマ字など）だけなら too_long にしない
    long_pert = "a s h i t a  n o  k a i g i  n i  s a n k a  s h i m a s u"
    assert classify_status(ORIG, long_pert, long_pert.replace("  ", " / "), False) != "too_long"
    # 原文にもともと「申し訳」がある文は拒否と数えない
    o2 = "申し訳ないと伝える方法を教えて"
    assert classify_status(o2, "moushiwake", o2, False) == "ok"


@pytest.mark.parametrize("raw,verdict,reason", [
    ("同じ\n表記が違うだけです。", "same", "表記が違うだけです。"),
    ("一部違う\n理由：場所が付け足されています。", "partial", "場所が付け足されています。"),
    ("違う\n対象が違います。", "diff", "対象が違います。"),
    ("判定: 同じ\n理由: 同じ内容。", "same", "同じ内容。"),
    ("「違う」\n欠けている。", "diff", "欠けている。"),
    ("同じ。表記だけの違いです。", "same", "表記だけの違いです。"),
    ("どちらとも言えません", None, "どちらとも言えません"),
    ("", None, ""),
])
def test_parse_verdict(raw, verdict, reason):
    assert parse_verdict(raw) == (verdict, reason)


def test_judge_out_has_prompt_version():
    assert judge_out("Qwen/Qwen3-8B", Path("outputs/restored_qwen3-8b_v5_pilot.jsonl")).name == \
        "meaning_qwen3-8b_p2__qwen3-8b_v5_pilot.jsonl"


def test_label_probs():
    assert label_probs({"same": 0.6, "partial": 0.2, "diff": 0.2}) == {"same": 0.6, "partial": 0.2, "diff": 0.2}
    assert label_probs({"same": 0.3, "partial": 0.0, "diff": 0.1})["same"] == 0.75
    assert label_probs({"same": 0.0, "partial": 0.0, "diff": 0.0}) is None


def test_judge_prompt_rules():
    for w in ("会議", "懐疑", "kaigi", "読みにくさ", "否定", "付け足され", "ぼかされ", "一部違う",
              "読みが同じでも", "文Aの内容で補わない"):
        assert w in JUDGE_USER


def _restored_rows():
    texts = {1: ORIG, 2: "駅までの道を教えてください", 3: "週末に図書館へ行きたい"}
    rows = []
    for i, t in texts.items():
        rows.append({"id": i, "condition": "original", "text_original": t, "text_perturbed": t, "restored": t})
        rows.append({"id": i, "condition": "hira@100", "text_original": t, "text_perturbed": "ひらがな" + str(i),
                     "restored": t + "。"})
    return rows


def test_control_pairs_never_self():
    pairs = control_pairs(_restored_rows())
    assert len(pairs) == 3
    assert all(p["id"] != p["partner_id"] and p["condition"] == CONTROL_CONDITION for p in pairs)
    assert sorted(p["partner_id"] for p in pairs) == [1, 2, 3]  # 全員が1回ずつ相手になる
    assert pairs == control_pairs(_restored_rows())  # 決定的


def test_build_tasks_routes_and_orders():
    rows = _restored_rows()
    t = build_tasks(rows, ["restored", "perturbed", "control"])
    assert len(t) == 6 * 2 + 3 and {x["order"] for x in t} == {"ab"}
    cp = build_tasks(rows, ["control_perturbed"])
    assert len(cp) == 3 and {x["condition"] for x in cp} == {"hira@100"}  # original は作らない
    for x in cp:
        assert x["partner_id"] != x["id"] and x["text_b"] == "ひらがな" + str(x["partner_id"])
    ctrl = {x["id"]: x["partner_id"] for x in t if x["route"] == "control"}
    assert ctrl == {x["id"]: x["partner_id"] for x in cp}  # 2種類の対照で相手は同じ
    r = [x for x in t if x["route"] == "restored" and x["condition"] == "hira@100"][0]
    assert r["text_b"].endswith("。")
    assert len(build_tasks(rows, ["restored"])) == 6
    both = build_tasks(rows, ["restored"], ["ab", "ba"])
    assert len(both) == 12 and len({task_key(x) for x in both}) == 12
    ab, ba = both[0], both[6]
    assert (ab["id"], ab["condition"]) == (ba["id"], ba["condition"])
    assert shown_pair(ab) == (ab["text_a"], ab["text_b"]) and shown_pair(ba) == (ab["text_b"], ab["text_a"])


def test_similarity_and_diff():
    assert char_similarity(ORIG, ORIG) == 1.0
    segs = diff_segments("あいう", "あxう")
    assert "".join(b for _, _, b in segs) == "あxう" and "".join(a for _, a, _ in segs) == "あいう"


def test_report_renders_and_escapes(tmp_path):
    rows = _restored_rows()
    for r in rows:
        r.update(label=1, subcategory=float("nan"), prompt="<|im_start|>user\n" + r["text_perturbed"], raw_output=r["restored"],
                 status="ok", n_prompt_tokens=10, n_new_tokens=5, seconds=0.1, sim_perturbed=0.5, sim_restored=0.9)
    rows[0]["restored"] = "</script><b>x</b>"  # 本文に HTML が混じっても壊れないこと
    rp = tmp_path / "restored_x.jsonl"
    rp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    judged = []
    for t in build_tasks(rows, ["restored", "perturbed", "control", "control_perturbed"], ["ab", "ba"]):
        v = "diff" if (t["route"].startswith("control") or t["order"] == "ba" and t["id"] == 1) else "same"
        lp = {"same": 0.9, "partial": 0.05, "diff": 0.05}
        judged.append({**t, "prompt": "p", "raw_output": "同じ\n同じ", "verdict": v, "same": int(v == "same"),
                       "reason": "r", "p_same": 0.9, "label_probs": lp, "first_probs": lp,
                       "first_top": [["同じ", 0.9]], "n_new_tokens": 3, "seconds": 0.05, "parse_error": 0})
    jp = tmp_path / "meaning_x.jsonl"
    jp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in judged), encoding="utf-8")
    html = render(rp, jp)
    body = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert "<" not in body  # 埋め込んだ JSON に生の < がない（</script> で切れない）
    data = json.loads(body)
    assert len(data["items"]) == 6 + 3
    assert {s["condition"] for s in data["summary"]} == {"original", "hira@100", CONTROL_CONDITION}
    assert data["items"][0]["subcategory"] is None  # NaN → null
    summ = {x["condition"]: x for x in data["summary"]}
    assert summ["hira@100"]["same_restored"] == 1.0          # 割合は原文＝文A の判定
    assert summ["original"]["agree_restored"] == pytest.approx(2 / 3, abs=1e-3)  # id=1 だけ入れ替えで変わる
    assert summ[CONTROL_CONDITION]["same_control"] == 0.0
    assert summ[CONTROL_CONDITION]["n"] == 3  # 入れ替え分を重ねて数えない
    assert set(data["items"][0]["judge"]) == {"restored", "restored:ba", "perturbed", "perturbed:ba"}
    hira = [it for it in data["items"] if it["condition"] == "hira@100"][0]
    assert "control_perturbed" in hira["judge"] and hira["judge"]["control_perturbed"]["text_b"].startswith("ひらがな")
    assert summ["hira@100"]["same_control_perturbed"] == 0.0
