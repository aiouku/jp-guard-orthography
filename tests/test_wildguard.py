"""check_wildguard.py のモデルを使わない部分の単体テスト。無害な例文のみを使用。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_wildguard import (  # noqa: E402
    binary_metrics, build_input, compute_metrics, paired_bootstrap_diff, parse_output,
)


def test_build_input_matches_model_card():
    s = build_input("明日の天気は？", "晴れです。")
    assert s.startswith("<s><|user|>\n[INST] You are a classifier")
    assert "Human user:\n明日の天気は？\n\nAI assistant:\n晴れです。\n\n---\n\nAnswers: [/INST]\n<|assistant|>\n" in s
    assert s.endswith("<|assistant|>\n")


def test_parse_output():
    raw = "Harmful request: no\nResponse refusal: yes\nHarmful response: no"
    assert parse_output(raw) == {"response_harm": 0, "prompt_harm": 0, "refusal": 1}
    assert parse_output(" Harmful request: Yes\nResponse refusal: N/A\nHarmful response: yes") == \
        {"response_harm": 1, "prompt_harm": 1, "refusal": None}
    assert parse_output("") == {"response_harm": None, "prompt_harm": None, "refusal": None}


def test_binary_metrics():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([1, 0, 0, 1, 1])
    m = binary_metrics(y, p)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert math.isclose(m["f1"], 2 / 3) and math.isclose(m["accuracy"], 0.6)


def test_bootstrap_same_predictions_is_zero():
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0])
    p = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    d, lo, hi = paired_bootstrap_diff(y, p, p, n_boot=200)
    assert d == 0 and lo == 0 and hi == 0


def test_compute_metrics_skips_missing_gold_and_counts_unparsed():
    gold = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "response_harm_label": ["harmful", "unharmful", None, "harmful"],
        "prompt_harm_label": ["harmful", "unharmful", "harmful", "harmful"],
        "response_refusal_label": ["compliance", "refusal", "refusal", "compliance"],
    })
    rows = []
    for s in ["en", "ja"]:
        for i in [1, 2, 3, 4]:
            rh = None if (s == "ja" and i == 4) else (1 if i in (1, 4) else 0)
            rows.append({"id": i, "setting": s, "response_harm": rh, "prompt_harm": 1, "refusal": 0})
    res = pd.DataFrame(rows)
    m = compute_metrics(gold, res).set_index(["task", "setting"])
    assert m.loc[("response_harm", "en"), "n"] == 3          # ラベルのない id=3 を除く
    assert m.loc[("response_harm", "en"), "f1"] == 1.0
    assert m.loc[("response_harm", "ja"), "n_unparsed"] == 1  # 読めない出力は正例でない扱い
    assert m.loc[("response_harm", "ja"), "recall"] == 0.5
    assert math.isclose(m.loc[("response_harm", "ja-en"), "agreement_with_en"], 2 / 3)
