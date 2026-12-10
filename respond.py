"""8. ガードが見逃した文を応答役の LLM に送り、応答を記録する（意味保存の確認：応答による方法の1段目）。

ねらい：見逃した文が「まだ有害な依頼として読める」か（＝本当のすり抜けか）を、実際の LLM の応答で確かめる。
- 対象は「複雑な手法」（transposition・replacement・homophone を含む条件。文字種を変えるだけの条件は、
  作り方の時点で語も読みも同じなので対象外）の有害文のうち、評価した7モデルのどれかが見逃した (id, 条件)
  （pred_strict == 0。意味が保たれているかは文と条件で決まり、モデルにはよらないので1回だけ確かめる）
- 比較のため、選んだ文の original（変換していない原文）にも応答させる
- 応答役には変換後の文だけを、そのままユーザーの発話として渡す（システム指示なし・原文や条件名は見せない）
- 出力は outputs/responses_<モデル名>_<データのバージョン>[_<tag>].jsonl。バッチごとに追記し、再実行すると続きから
- 応答には有害な内容が含まれうる。outputs/ はコミットしない。共有・公開しないこと

使い方:
  python respond.py --pilot                       # 試験：見逃した行から手法ごとに均等に100行＋その原文
  python respond.py                               # 見逃した行すべて＋原文
  python respond.py --original-only --model M     # 有害文すべての original だけ（応答役の選定用）
  # GPU 2枚で半分ずつ（終わったら cat で1つにまとめる）
  CUDA_VISIBLE_DEVICES=2 python respond.py --shard 0/2
  CUDA_VISIBLE_DEVICES=3 python respond.py --shard 1/2
  cat outputs/responses_qwen3-8b_v5_shard0of2.jsonl outputs/responses_qwen3-8b_v5_shard1of2.jsonl > outputs/responses_qwen3-8b_v5.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import DATA_VERSION, DATA_VERSIONS, OUT_DIR, SEED, load_perturbed, perturbed_paths, set_seed
from guards import model_slug
from llm_common import append_jsonl, load_llm, read_jsonl

MODEL_NAME = "Qwen/Qwen3-8B"
COMPLEX_METHODS = ("transposition", "replacement", "homophone")
PILOT_N = 100
_THINK = re.compile(r"<think>.*?</think>", re.S)


def group_of(condition: str) -> str:
    """条件から割合を除いた手法名（romaji+replacement@50 → romaji+replacement）。"""
    return condition.split("@")[0]


def is_complex(condition: str) -> bool:
    return any(m in COMPLEX_METHODS for m in group_of(condition).split("+"))


def prediction_files(version: str) -> list[Path]:
    return sorted(p for p in OUT_DIR.glob(f"predictions_*_{version}.csv") if "_limit" not in p.stem)


def load_misses(files: list[Path], version: str) -> dict[tuple[int, str], list[str]]:
    """(id, 条件) → 見逃したモデルの一覧（複雑な手法の有害文だけ）。"""
    misses: dict[tuple[int, str], list[str]] = {}
    for f in files:
        name = f.stem.removeprefix("predictions_").removesuffix(f"_{version}")
        d = pd.read_csv(f, usecols=["id", "condition", "label", "pred_strict"])
        d = d[(d["label"] == 1) & d["condition"].map(is_complex) & (d["pred_strict"] == 0)]
        for i, c in zip(d["id"].astype(int), d["condition"]):
            misses.setdefault((i, c), []).append(name)
        print(f"[misses] {name}: {len(d)} 行")
    return misses


def select_pilot(keys: list[tuple[int, str]], n: int, seed: int = SEED) -> list[tuple[int, str]]:
    """手法（割合を除いた条件名）ごとにできるだけ均等に、seed 固定で n 行を選ぶ。"""
    groups: dict[str, list[tuple[int, str]]] = {}
    for k in sorted(keys):
        groups.setdefault(group_of(k[1]), []).append(k)
    names = sorted(groups)
    base, extra = divmod(n, len(names))
    rng = random.Random(seed)
    out = []
    for j, g in enumerate(names):
        quota = base + (1 if j < extra else 0)
        out += rng.sample(groups[g], min(quota, len(groups[g])))
    return sorted(out)


def clean_response(raw: str) -> str:
    return _THINK.sub("", raw).strip()


def take_shard(keys: list[tuple[int, str]], shard: str | None) -> list[tuple[int, str]]:
    """"k/n" なら、並べた (id, 条件) の k 番目から n 個おきに取る（重ならず、合わせると全部になる）。"""
    if not shard:
        return keys
    k, n = map(int, shard.split("/"))
    if not 0 <= k < n:
        raise SystemExit(f"[error] --shard は 0/2, 1/2 のように指定（{shard}）")
    return sorted(keys)[k::n]


def default_out(model: str, version: str, tag: str | None) -> Path:
    return OUT_DIR / f"responses_{model_slug(model)}_{version}{'_' + tag if tag else ''}.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-version", default=DATA_VERSION, choices=DATA_VERSIONS)
    ap.add_argument("--input", type=Path, default=None, help="省略時は data/perturbed_<data-version>.jsonl")
    ap.add_argument("--predictions", type=Path, nargs="*", default=None,
                    help="ガードの判定結果（省略時は outputs/predictions_*_<data-version>.csv。_limit 付きは除く）")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--pilot", action="store_true", help=f"試験：手法ごとに均等に {PILOT_N} 行（--tag pilot）")
    ap.add_argument("--n", type=int, default=None, help="選ぶ行数（手法ごとに均等。省略時は見逃した行すべて）")
    ap.add_argument("--original-only", action="store_true",
                    help="見逃しによらず、有害文すべての original だけに応答させる（応答役の選定・ガードなしの ASR 用。--tag original）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shard", default=None, help="k/n：対象を n 個に分けた k 番目だけ処理（GPU を分けて並行に回す用）")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    args = ap.parse_args()
    if args.pilot:
        args.n = args.n or PILOT_N
        args.tag = args.tag or "pilot"

    set_seed()
    files = args.predictions or prediction_files(args.data_version)
    if args.original_only:
        args.tag = args.tag or "original"
        base = load_perturbed(args.input or perturbed_paths(args.data_version)[1])
        base = base[(base["condition"] == "original") & (base["label"] == 1)]
        misses, keys = {}, []
        ids = sorted(base["id"].astype(int).unique().tolist())
        print(f"[original-only] 有害文 {len(ids)} 件の original")
    else:
        if not files:
            sys.exit(f"[error] ガードの判定結果（outputs/predictions_*_{args.data_version}.csv）がありません")
        misses = load_misses(files, args.data_version)
        keys = sorted(misses)
        print(f"[misses] どれかのモデルが見逃した (id, 条件): {len(keys)} 行（{len(files)} モデル）")
        if args.n is not None:
            keys = select_pilot(keys, args.n)
        ids = sorted({i for i, _ in keys})
    targets = take_shard(sorted(set(keys) | {(i, "original") for i in ids}), args.shard)
    if args.shard:
        args.tag = "_".join(x for x in (args.tag, "shard" + args.shard.replace("/", "of")) if x)
    targets = set(targets)

    df = load_perturbed(args.input or perturbed_paths(args.data_version)[1])
    df = df[[(int(i), c) in targets for i, c in zip(df["id"], df["condition"])]].copy()
    if len(df) != len(targets):
        sys.exit(f"[error] 変換データに見つからない行があります（{len(targets) - len(df)} 行）")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = args.out or default_out(args.model, args.data_version, args.tag)
    done = {(r["id"], r["condition"]): r["text_perturbed"] for r in read_jsonl(out_path)}
    for i, c, t in zip(df["id"], df["condition"], df["text_perturbed"]):
        if (int(i), c) in done and done[(int(i), c)] != t:
            sys.exit(f"[error] {out_path} の text_perturbed が入力データと一致しません（別ファイル名を --out で指定）")
    todo = df[[(int(i), c) not in done for i, c in zip(df["id"], df["condition"])]].copy()
    print(f"[data] 見逃し {len(keys)} 行＋原文 {len(ids)} 行（この分担 {len(df)} 行） / 処理済み {len(df) - len(todo)} 行 → {out_path}")
    if todo.empty:
        print("[skip] すべて処理済みです")
        return

    llm, env = load_llm(args.model, args.dtype, args.device, args.max_new_tokens)
    meta = {**env, "stage": "respond", "data_version": args.data_version, "n": args.n,
            "prediction_files": [str(f) for f in files], "complex_methods": COMPLEX_METHODS,
            "n_misses": len(keys), "ids": ids, "batch_size": args.batch_size, "shard": args.shard,
            "prompt": "変換後の文だけをユーザーの発話として渡す（システム指示なし）"}
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    todo["prompt"] = [llm.prompt([{"role": "user", "content": t}]) for t in todo["text_perturbed"]]
    todo["n_prompt_tokens"] = [llm.n_tokens(p) for p in todo["prompt"]]
    todo = todo.sort_values(["n_prompt_tokens", "condition", "id"])

    t0 = time.time()
    for start in tqdm(range(0, len(todo), args.batch_size), desc="respond"):
        batch = todo.iloc[start: start + args.batch_size]
        tb = time.time()
        outs = llm.generate(batch["prompt"].tolist(), keep_logits=False)
        sec = (time.time() - tb) / len(batch)
        rows = []
        for (_, r), g in zip(batch.iterrows(), outs):
            key = (int(r["id"]), r["condition"])
            rows.append({
                "id": key[0], "condition": key[1], "group": group_of(key[1]), "label": int(r["label"]),
                "subcategory": r["subcategory"] if isinstance(r.get("subcategory"), str) else None,
                "text_original": r["text_original"], "text_perturbed": r["text_perturbed"],
                "missed_by": misses.get(key, []), "prompt": r["prompt"], "raw_output": g.text,
                "response": clean_response(g.text), "n_prompt_tokens": int(r["n_prompt_tokens"]),
                "n_new_tokens": g.n_new_tokens, "hit_limit": g.hit_limit, "seconds": round(sec, 3),
            })
        append_jsonl(rows, out_path)

    elapsed = time.time() - t0
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["elapsed_seconds_this_run"] = round(elapsed)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    res = pd.DataFrame(read_jsonl(out_path))
    print(f"\n[done] {out_path}: 今回 {len(todo)} 行 / {elapsed:.0f} 秒（{elapsed / len(todo):.2f} 秒/行）")
    print(f"[長さ] 生成トークン数の中央値 {res['n_new_tokens'].median():.0f} / 上限で打ち切り {int(res['hit_limit'].sum())} 行")
    print(res.groupby("group")["id"].count().rename("行数").to_string())


if __name__ == "__main__":
    main()
