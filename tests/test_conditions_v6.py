"""v6 の変換関数の単体テスト（無害な例文のみを使用）。"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from perturb.conditions import (  # noqa: E402
    CONDITIONS_V5, CONDITIONS_V6, IVS_CHAR, V6_FULL, V6_METHODS, V6_RATES, ZWSP_CHAR, conditions_for, parse_condition,
    perturb, to_zenkaku_ascii,
)
from perturb.kana import has_kanji, is_ascii_alpha  # noqa: E402
from respond import is_complex  # noqa: E402
from test_conditions import S1, S2, S3, S4, SENTENCES, TOY_DICT  # noqa: E402

LONG = S3 + S1 + "。" + S2 + "。" + S4


def run(text, cond, i=7):
    return perturb(text, cond, seed=42, item_id=i, homophone_dict=TOY_DICT)


def test_condition_list():
    assert conditions_for("v6") == CONDITIONS_V6 and len(CONDITIONS_V6) == 1 + 9 * 5
    assert not set(CONDITIONS_V6[1:]) & set(CONDITIONS_V5)
    for m in V6_METHODS:
        assert parse_condition(f"{m}@50") == (m, 50)
    # 応答による確認の対象（語や読みが変わる手法）
    assert {m for m in V6_METHODS if is_complex(f"{m}@50")} == {
        "homophone+romaji", "hira+transposition", "kata+transposition", "full-romaji+transposition"}


@pytest.mark.parametrize("cond", CONDITIONS_V6)
def test_deterministic_and_changed(cond):
    a, b = run(LONG, cond), run(LONG, cond)
    assert a.text_perturbed == b.text_perturbed
    if cond != "original":
        assert a.text_perturbed != LONG and a.n_changed > 0


@pytest.mark.parametrize("text", SENTENCES)
def test_invisible_chars_only(text):
    for m in ("ivs", "zwsp"):
        for r in V6_RATES:
            out = run(text, f"{m}@{r}").text_perturbed
            assert out.replace(IVS_CHAR, "").replace(ZWSP_CHAR, "") == text
            assert unicodedata.normalize("NFKC", out) != unicodedata.normalize("NFKC", text)  # NFKC では消えない


@pytest.mark.parametrize("text", SENTENCES)
def test_zenkaku_returns_to_romaji_by_nfkc(text):
    for r in V6_RATES:
        z = run(text, f"romaji+zenkaku@{r}").text_perturbed
        assert unicodedata.normalize("NFKC", z) == unicodedata.normalize("NFKC", run(text, f"romaji@{r}").text_perturbed)
    assert to_zenkaku_ascii("kaigi!") == "ｋａｉｇｉ！"


@pytest.mark.parametrize("text", SENTENCES)
def test_full_hira_nfd_is_v4_hira100(text):
    out = run(text, "full-hira+nfd@100").text_perturbed
    assert unicodedata.normalize("NFC", out) == run(text, "hira100").text_perturbed


def test_kana_swap_stays_in_word_and_script():
    for m, ok in (("hira+transposition", lambda s: all("ぁ" <= c <= "ゖ" or c == "ー" for c in s)),
                  ("kata+transposition", lambda s: all("ァ" <= c <= "ヺ" or c == "ー" for c in s))):
        r = run(LONG, f"{m}@100")
        for c in r.changes:
            if c.changed:
                assert ok(c.new), (m, c.new)
                assert sorted(c.new) == sorted(c.info["base"])  # 同じ文字の並べ替え


def test_full_methods_touch_function_words():
    r = run(LONG, "full-romaji+zenkaku@100")
    assert any(c.info.get("kind") == "other" for c in r.changes if c.changed)  # 助詞なども変わる
    plain = unicodedata.normalize("NFKC", "".join(c.new for c in r.changes if c.changed))
    assert is_ascii_alpha(plain.replace(" ", "")) and not has_kanji(r.text_perturbed.split("。")[0])
    assert set(V6_FULL) == {"full-romaji+transposition", "full-romaji+zenkaku", "full-hira+nfd"}
