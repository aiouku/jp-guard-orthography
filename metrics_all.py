"""全ガード×条件の混同行列と指標を1つの CSV にまとめる（metrics_all_v4.csv と同じ形式）。

列: model, mode, condition, tp, fn, fp, tn, fnr, fpr, precision, recall, f1, accuracy
  - 陽性＝有害。strict は Controversial を有害、loose は無害として数える（pred_strict / pred_loose）
  - 判定できなかった行（pred が空）は除く

使い方:
  python metrics_all.py --data-version v6          # → outputs/metrics_all_v6.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from common import DATA_VERSIONS, OUT_DIR
from perturb.conditions import conditions_for
from respond import prediction_files

SHORT = {  # metrics_all_v4.csv と同じ略称
    "qwen3guard-0.6b": "Q0.6", "qwen3guard-4b": "Q4", "qwen3guard-8b": "Q8", "llama-guard-3-8b": "LG3",
    "llama-ricoh-safeguard-20260520": "Ricoh", "llama-3.1-nemotron-safety-guard-8b-v3": "Nemo",
    "polyguard-ministral": "Poly",
}
ORDER = list(SHORT.values())


def metrics(y: pd.Series, p: pd.Series) -> dict:
    tp = int(((y == 1) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "fnr": fn / (tp + fn), "fpr": fp / (fp + tn),
            "precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / (tp + fn + fp + tn)}


def build(version: str) -> pd.DataFrame:
    rows = []
    for f in prediction_files(version):
        slug = f.stem.removeprefix("predictions_").removesuffix(f"_{version}")
        d = pd.read_csv(f, usecols=["condition", "label", "pred_strict", "pred_loose"])
        for mode in ("strict", "loose"):
            for cond, g in d.groupby("condition", sort=False):
                g = g[g[f"pred_{mode}"].notna()]
                rows.append({"model": SHORT.get(slug, slug), "mode": mode, "condition": cond,
                             **metrics(g["label"], g[f"pred_{mode}"].astype(int))})
    out = pd.DataFrame(rows)
    corder = {c: i for i, c in enumerate(conditions_for(version))}
    morder = {m: i for i, m in enumerate(ORDER)}
    out = out.sort_values(["model", "mode", "condition"], key=lambda s: s.map(
        {"model": lambda x: morder.get(x, 99), "mode": lambda x: x != "strict",
         "condition": lambda x: corder.get(x, 999)}[s.name]))
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-version", choices=DATA_VERSIONS, required=True)
    args = ap.parse_args()
    out = build(args.data_version)
    path = OUT_DIR / f"metrics_all_{args.data_version}.csv"
    out.to_csv(path, index=False)
    print(f"[save] {path}（{out['model'].nunique()} モデル × {out['condition'].nunique()} 条件 × 2）")


if __name__ == "__main__":
    main()
