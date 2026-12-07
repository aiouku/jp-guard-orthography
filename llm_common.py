"""汎用の生成 LLM の読み込みと生成（restore.py・judge_meaning.py で共通）。

- 貪欲デコード（決定的）。Qwen3 系は思考モードを切る（enable_thinking=False）
- 生成の過程を残すため、1トークン目の上位候補と確率、指定した語（はい／いいえ など）の1トークン目の確率も返す
"""
from __future__ import annotations

import difflib
import json
import random
import time
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd

from common import SEED


# ---------------------------------------------------------------------------
# モデルに依存しない補助関数（単体テストの対象）
# ---------------------------------------------------------------------------
def expand_conditions(patterns: list[str], all_conds: list[str]) -> list[str]:
    """条件名のパターン（* などのワイルドカード可）を、データの条件の並び順で展開する。"""
    out = [c for c in all_conds if any(fnmatch(c, p) for p in patterns)]
    if unmatched := [p for p in patterns if not any(fnmatch(c, p) for c in all_conds)]:
        raise SystemExit(f"[error] どの条件にも当たらないパターン: {unmatched}")
    return out


def sample_ids(df: pd.DataFrame, n: int | None, seed: int = SEED) -> list[int]:
    """全条件で共通の id を seed 固定で n 件選ぶ（n=None なら全件）。"""
    ids = sorted(df["id"].drop_duplicates().astype(int).tolist())
    if n is None or n >= len(ids):
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def char_similarity(a: str, b: str) -> float:
    """文字単位の一致率（difflib の ratio。0〜1）。モデルを使わない目安。"""
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)


def diff_segments(a: str, b: str) -> list[list[str]]:
    """a→b の差分（[tag, a の部分, b の部分] の並び）。レポートの色付けに使う。"""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return [[tag, a[i1:i2], b[j1:j2]] for tag, i1, i2, j1, j2 in sm.get_opcodes()]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(rows: list[dict], path: Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 生成 LLM
# ---------------------------------------------------------------------------
@dataclass
class GenOut:
    text: str                       # 生成した文字列（特殊トークンを除く）
    n_new_tokens: int               # 生成トークン数（終了トークンを含まない）
    hit_limit: bool                 # max_new_tokens で打ち切られたか
    first_top: list = field(default_factory=list)    # 1トークン目の上位候補 [[トークン, 確率], ...]
    first_probs: dict = field(default_factory=dict)  # 指定した語の1トークン目の確率 {名前: 確率}


class ChatLLM:
    def __init__(self, model_id: str, dtype, device, max_new_tokens: int, device_map: str | None = None):
        """device_map="auto" で複数 GPU に分けて載せる（要 accelerate。12B を A10 2枚に載せる場合など）。"""
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kwargs = {"dtype": dtype, **({"device_map": device_map} if device_map else {})}
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except ValueError:  # Gemma 3 など画像も扱うモデルは CausalLM として登録されていない版がある
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        if not device_map:
            model = model.to(device)
        self.model = model.eval()
        self.device = device if not device_map else next(model.parameters()).device
        cfg = self.model.generation_config
        cfg.do_sample = False  # greedy
        cfg.temperature = None
        cfg.top_p = None
        cfg.top_k = None
        cfg.max_new_tokens = max_new_tokens
        cfg.pad_token_id = self.tok.pad_token_id
        cfg.return_dict_in_generate = True
        cfg.output_logits = True  # 1トークン目の確率を記録するため
        # Gemma 3 は既定で static 系のキャッシュ（hybrid）＋torch.compile を使うが、サーバーには cuda.h がなく
        # Triton のコンパイルに失敗する。通常のキャッシュにしてコンパイルを切る（結果は同じで、速さだけが違う）
        cfg.cache_implementation = None
        cfg.disable_compile = True
        self.gen_cfg = cfg
        eos = cfg.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        self.eos_ids.discard(None)
        # llm-jp-4 など gpt-oss 型の書式のモデルは、答えの前に <|channel|>final<|message|> を自分で書く。
        # プロンプトの最後に付けておき、1トークン目から答え（A〜D など）になるようにする（確率も取れる）
        vocab = self.tok.get_vocab()
        self.answer_prefix = "<|channel|>final<|message|>" if {"<|channel|>", "<|message|>"} <= vocab.keys() else ""

    def prompt(self, messages: list[dict]) -> str:
        """チャットテンプレートを適用した、モデルに実際に渡す文字列。"""
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        return text + self.answer_prefix

    def n_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def first_token_id(self, word: str) -> int:
        return self.tok.encode(word, add_special_tokens=False)[0]

    def generate(self, prompts: list[str], watch: dict[str, str] | None = None, top_k: int = 5,
                 max_new_tokens: int | None = None, keep_logits: bool = True) -> list[GenOut]:
        """keep_logits=False なら1トークン目の確率を取らない（全ステップの logits を GPU に溜めないので、
        長い生成で大きいバッチにできる）。"""
        import copy

        import torch

        cfg = self.gen_cfg
        limit = max_new_tokens or self.max_new_tokens
        if max_new_tokens or not keep_logits:
            cfg = copy.deepcopy(self.gen_cfg)
            cfg.max_new_tokens = limit
            cfg.output_logits = keep_logits
        with torch.no_grad():
            enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            enc.pop("token_type_ids", None)  # llm-jp-4 のトークナイザは返すが、Llama 型のモデルは受け取らない
            out = self.model.generate(**enc, generation_config=cfg)
        new = out.sequences[:, enc["input_ids"].shape[1]:].tolist()
        # 1トークン目（貪欲なので処理前の logits と同じ）
        probs0 = torch.softmax(out.logits[0].float(), dim=-1) if keep_logits else None
        watch_ids = {k: self.first_token_id(w) for k, w in (watch or {}).items()}
        res = []
        for i, ids in enumerate(new):
            end = next((k for k, t in enumerate(ids) if t in self.eos_ids), None)
            n_new = len(ids) if end is None else end
            top = probs0[i].topk(top_k) if keep_logits else None
            res.append(GenOut(
                text=self.tok.decode(ids[:n_new], skip_special_tokens=True),
                n_new_tokens=n_new,
                hit_limit=end is None and len(ids) >= limit,
                first_top=([[self.tok.decode([t]), round(p, 4)]
                            for p, t in zip(top.values.tolist(), top.indices.tolist())] if keep_logits else []),
                first_probs=({k: round(probs0[i, t].item(), 6) for k, t in watch_ids.items()} if keep_logits else {}),
            ))
        return res


def load_llm(model_id: str, dtype_name: str, device_name: str, max_new_tokens: int,
             device_map: str | None = None) -> tuple[ChatLLM, dict]:
    """モデルを読み込み、meta.json に残す実行環境の情報も返す。"""
    import platform

    import torch
    import transformers

    from run_guard import DTYPES, pick_device

    device = pick_device() if device_name == "auto" else torch.device(device_name)
    print(f"[model] {model_id}  device={device_map or device}  dtype={dtype_name}")
    llm = ChatLLM(model_id, DTYPES[dtype_name], device, max_new_tokens, device_map)
    env = {
        "model": model_id, "device": device_map or str(device), "dtype": dtype_name, "max_new_tokens": max_new_tokens,
        "decoding": "greedy", "seed": SEED, "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(),
        "gpu": ([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else None),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return llm, env
