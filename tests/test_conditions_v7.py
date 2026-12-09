"""v7 の変換関数の単体テスト（無害な例文のみを使用）。"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from perturb.conditions import (  # noqa: E402
    CONDITIONS_V4, CONDITIONS_V5, CONDITIONS_V6, CONDITIONS_V7, V7_FULL, conditions_for, perturb,
)
from perturb.kana import kana_to_romaji_display  # noqa: E402
from respond import is_checked  # noqa: E402
from test_conditions import S1, S2, S3, S4, SENTENCES, TOY_DICT  # noqa: E402

S5 = "私は東京へ行って、本を読みたいです。"
S6 = "スポーツカーを渡す方法を思う"
S7 = "こんにちは、まっちゃのジュースを飲もう。著作権でPythonを学ぶ"
ALL = [*SENTENCES, S5, S6, S7]
LONG = S3 + S1 + "。" + S2 + "。" + S4


def run(text, cond, i=7):
    return perturb(text, cond, seed=42, item_id=i, homophone_dict=TOY_DICT)


def test_condition_list():
    assert conditions_for("v7") == CONDITIONS_V7 and len(CONDITIONS_V7) == 1 + 8
    assert not set(CONDITIONS_V7[1:]) & set(CONDITIONS_V4 + CONDITIONS_V5 + CONDITIONS_V6)
    # 応答による確認：v7 は全条件、v4 は文全体の文字種の5条件
    assert all(is_checked(c, "v7") for c in CONDITIONS_V7[1:]) and not is_checked("original", "v7")
    assert [c for c in CONDITIONS_V4 if is_checked(c, "v4")] == [
        "hira100", "kata100", "hankata100", "romaji100", "romaji100_space"]


@pytest.mark.parametrize("cond,expected", [
    ("hira100_space", "わたし は とうきょう へ いって、ほん を よみたい です。"),
    ("kata100_space", "ワタシ ハ トウキョウ ヘ イッテ、ホン ヲ ヨミタイ デス。"),
    ("hankata100_space", "ﾜﾀｼ ﾊ ﾄｳｷｮｳ ﾍ ｲｯﾃ、ﾎﾝ ｦ ﾖﾐﾀｲ ﾃﾞｽ。"),
    ("hira100_space_kata", "わたし は とうきょう へ いって、ほん を よみたい です。"),
    ("romaji100_space_short", "watashi wa tokyo e itte, hon o yomitai desu."),
    ("romaji100_space_typed", "watasi ha toukyou he itte, hon wo yomitai desu."),
])
def test_examples_s5(cond, expected):
    assert run(S5, cond).text_perturbed == expected


@pytest.mark.parametrize("cond,expected", [
    ("hira100_space", "すぽーつかー を わたす ほうほう を おもう"),
    ("hira100_space_kata", "スポーツカー を わたす ほうほう を おもう"),
    ("romaji100_space_short", "supotsuka o watasu hoho o omou"),  # 動詞の語尾の う（omou）は残す
    ("romaji100_space_typed", "supo-tuka- wo watasu houhou wo omou"),
])
def test_examples_s6(cond, expected):
    assert run(S6, cond).text_perturbed == expected


def test_examples_misc():
    assert run(S3, "romaji100_space_short").text_perturbed == \
        "kohi o nonde, atarashii hon o yomitai desu.\nshumatsu wa koen de sanpo shimashita."
    assert run(S7, "romaji100_space_typed").text_perturbed == \
        "konnitiha, mattya no zyu-su wo nomou. tyosakuken de Python wo manabu"
    assert run(S7, "romaji100_space_short").text_perturbed.startswith("konnichiwa, matcha no jusu o nomou.")


@pytest.mark.parametrize("kana,short,typed", [
    ("とうきょう", "tokyo", "toukyou"), ("こーひー", "kohi", "ko-hi-"), ("おおきい", "okii", "ookii"),
    ("ふうせん", "fusen", "huusen"), ("せんせい", "sensei", "sensei"), ("いいえ", "iie", "iie"),
    ("しゃしん", "shashin", "syasin"), ("まっちゃ", "matcha", "mattya"), ("ちず", "chizu", "tizu"),
])
def test_romaji_styles(kana, short, typed):
    assert kana_to_romaji_display(kana, style="short") == short
    assert kana_to_romaji_display(kana, style="typed") == typed


@pytest.mark.parametrize("text", ALL)
@pytest.mark.parametrize("script", ["hira", "kata", "hankata", "romaji"])
def test_space_only_difference_from_v4(text, script):
    """スペースを除くと v4 の文全体の変換と同じ（romaji は v4 romaji100_space と同じ）。"""
    if script == "romaji":
        assert run(text, "romaji100_space").text_perturbed.replace(" ", "") == run(text, "romaji100").text_perturbed
        return
    spaced = run(text, f"{script}100_space").text_perturbed
    assert spaced.replace(" ", "") == run(text, f"{script}100").text_perturbed
    # 区切りの位置は romaji100_space と同じ（語の数が同じ）
    assert spaced.count(" ") == run(text, "romaji100_space").text_perturbed.count(" ") - sum(
        run(text, "romaji100_space").text_perturbed.count(p + " ") for p in ",.!?")


@pytest.mark.parametrize("text", ALL)
def test_normalization_pairs(text):
    # 半角カナは NFKC で全角になる（全角の句読点 ？！ も半角になるので、両方 NFKC して比べる）/ 濁点分解は NFC で戻る
    nfkc = lambda s: unicodedata.normalize("NFKC", s)  # noqa: E731
    assert nfkc(run(text, "hankata100_space").text_perturbed) == nfkc(run(text, "kata100_space").text_perturbed)
    assert unicodedata.normalize("NFC", run(text, "hira100_space+nfd").text_perturbed) == \
        run(text, "hira100_space").text_perturbed


def test_nfd_actually_decomposes():
    t = run(S5, "hira100_space+nfd").text_perturbed
    assert t != run(S5, "hira100_space").text_perturbed and "゙" in t  # で → て＋゛


@pytest.mark.parametrize("text", ALL)
def test_keep_kata_only_differs_in_katakana_words(text):
    a = run(text, "hira100_space_kata").text_perturbed
    b = run(text, "hira100_space").text_perturbed
    assert len(a.split(" ")) == len(b.split(" "))
    for x, y in zip(a.split(" "), b.split(" ")):
        assert x == y or unicodedata.normalize("NFKC", x) != y  # 違うのは元がカタカナの部分だけ
    if any("ァ" <= ch <= "ヺ" for ch in text):
        assert a != b


@pytest.mark.parametrize("i", range(5))
def test_homophone_same_as_v5(i):
    """同音異字にする語と字は v5 homophone@100 と同じ。ほかの語はローマ字。"""
    r7 = run(LONG, "romaji100_space+homophone", i)
    r5 = run(LONG, "homophone@100", i)
    h7 = [(c.start_orig, c.new.strip()) for c in r7.changes if c.info.get("method") == "homophone"]
    h5 = [(c.start_orig, c.new) for c in r5.changes if c.changed]
    assert h7 == h5 and h7
    rest = r7.text_perturbed
    for _, w in h7:
        rest = rest.replace(w, "")
    assert all(ord(ch) < 128 for ch in rest)


@pytest.mark.parametrize("cond", CONDITIONS_V7[1:])
def test_deterministic_and_counts(cond):
    a, b = run(LONG, cond), run(LONG, cond)
    assert a.text_perturbed == b.text_perturbed != LONG
    assert a.n_changed > 0 and a.n_target > 0
    for c in a.changes:  # 記録した位置が変換後の文と一致する
        assert a.text_perturbed[c.start_new: c.start_new + len(c.new)] == c.new


def test_validate_finds_no_issues():
    import json

    from validate_dataset import find_issues

    rows = []
    for k, text in enumerate(ALL):
        for cond in CONDITIONS_V7:
            r = run(text, cond, k)
            rows.append({"id": k, "condition": cond, "text_original": text, "text_perturbed": r.text_perturbed,
                         "n_changed": r.n_changed, "changes_detail": json.dumps(r.changes_detail(), ensure_ascii=False)})
    issues = find_issues(pd.DataFrame(rows), TOY_DICT)
    assert issues.empty, issues[["condition", "issue", "detail"]].to_string()


def test_v7_full_table_matches_conditions():
    assert list(V7_FULL) == CONDITIONS_V7[1:]
