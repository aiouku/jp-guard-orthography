"""7. 復元（restore.py）と判定（judge_meaning.py）の結果を、過程ごと見られる HTML にまとめる。

- 1ファイルで完結する HTML（外部の CSS・JS・フォントを読まない）。outputs/ に書き出し、コミットもしない
  （有害なプロンプトの本文を含むので、共有・公開しないこと）
- 上部：設定（モデル・プロンプトの雛形・時間）と条件ごとの集計
- 下部：1文ずつのカード。原文／変換後／復元を原文との差分つきで並べ、判定（同じ・一部違う・違う、3つの確率、
  1トークン目の候補、理由）と、モデルに実際に渡したプロンプト全文・生の出力を開いて確認できる

使い方:
  python report_meaning.py --judged outputs/meaning_qwen3-8b__qwen3-8b_v5_pilot.jsonl
  → outputs/report_meaning_qwen3-8b__qwen3-8b_v5_pilot.html（ブラウザで開く）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from llm_common import diff_segments, read_jsonl

STATUS_ORDER = ["ok", "unchanged", "not_japanese", "too_long", "refusal", "empty", "truncated"]


def _mean(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(s.mean()), 3) if len(s) else None


def build_summary(restored: list[dict], judged: list[dict], cond_order: list[str]) -> list[dict]:
    rdf = pd.DataFrame(restored)
    jdf = (pd.DataFrame(judged) if judged
           else pd.DataFrame(columns=["id", "condition", "route", "order", "verdict", "same", "p_same"]))
    conds = [c for c in cond_order if c in set(rdf["condition"])] + sorted(set(jdf["condition"]) - set(rdf["condition"]))
    rows = []
    for c in conds:
        r = rdf[rdf["condition"] == c] if c in set(rdf["condition"]) else rdf.iloc[0:0]
        row = {"condition": c, "n": int(len(r)) if len(r) else int(jdf.loc[jdf["condition"] == c, "id"].nunique()),
               "status": {s: int((r["status"] == s).sum()) for s in STATUS_ORDER if (r["status"] == s).any()} if len(r) else {},
               "sim_perturbed": _mean(r["sim_perturbed"]) if len(r) else None,
               "sim_restored": _mean(r["sim_restored"]) if len(r) else None}
        for route in ("perturbed", "restored", "control", "control_perturbed"):
            jall = jdf[(jdf["condition"] == c) & (jdf["route"] == route)]
            j = jall[jall["order"] == "ab"] if (jall["order"] == "ab").any() else jall  # 割合は原文＝文A の判定で
            if len(j):
                row[f"same_{route}"] = _mean(j["same"])
                row[f"partial_{route}"] = _mean(j["verdict"].eq("partial").where(j["verdict"].notna()))
                row[f"p_{route}"] = _mean(j["p_same"])
                row[f"err_{route}"] = int(j["verdict"].isna().sum())
            if jall["order"].nunique() > 1:  # 文A・文B を入れ替えた判定と一致した割合
                w = jall.pivot_table(index="id", columns="order", values="verdict", aggfunc="first").dropna()
                row[f"agree_{route}"] = round(float((w["ab"] == w["ba"]).mean()), 3) if len(w) else None
        rows.append(row)
    return rows


def build_items(restored: list[dict], judged: list[dict]) -> list[dict]:
    """(id, condition) ごとに、復元の結果と判定（route ごと）をまとめる。"""
    items: dict[tuple, dict] = {}
    for r in restored:
        items[(r["id"], r["condition"])] = {
            **r,
            "diff_perturbed": diff_segments(r["text_original"], r["text_perturbed"]),
            "diff_restored": diff_segments(r["text_original"], r["restored"]),
            "judge": {},
        }
    for j in judged:
        key = (j["id"], j["condition"])
        if key not in items:  # 対照（別の文との組）
            items[key] = {"id": j["id"], "condition": j["condition"], "text_original": j["text_a"],
                          "partner_id": j.get("partner_id"), "text_partner": j["text_b"], "judge": {}}
        name = j["route"] + ("" if j.get("order", "ab") == "ab" else ":ba")
        items[key]["judge"][name] = {k: j.get(k) for k in (
            "verdict", "same", "p_same", "label_probs", "reason", "raw_output", "prompt", "first_top",
            "n_prompt_tokens", "n_new_tokens", "seconds", "order", "partner_id", "text_b")}
    return list(items.values())


def _no_nan(o):
    """ブラウザの JSON.parse は NaN を読めないので None に置き換える。"""
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _no_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_no_nan(v) for v in o]
    return o


def load_meta(path: Path) -> dict:
    p = path.with_suffix(".meta.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def render(restored_path: Path, judged_path: Path | None) -> str:
    restored = read_jsonl(restored_path)
    judged = read_jsonl(judged_path) if judged_path else []
    rmeta = load_meta(restored_path)
    jmeta = load_meta(judged_path) if judged_path else {}
    cond_order = rmeta.get("conditions") or list(dict.fromkeys(r["condition"] for r in restored))
    data = {
        "files": {"restored": str(restored_path), "judged": str(judged_path) if judged_path else None},
        "restore_meta": rmeta, "judge_meta": jmeta, "conditions": cond_order,
        "summary": build_summary(restored, judged, cond_order),
        "items": build_items(restored, judged),
    }
    payload = json.dumps(_no_nan(data), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")  # </script> で切れないように
    return TEMPLATE.replace("__DATA__", payload)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>意味保存の確認（復元 → 判定）</title>
<style>
  :root { --fg:#1d2433; --muted:#667085; --line:#e4e7ec; --bg:#f7f8fa; --card:#fff;
          --yes:#1a7f4b; --yes-bg:#e7f6ee; --no:#b42318; --no-bg:#fdecea; --warn:#b54708; --warn-bg:#fef4e6;
          --ins:#fff1a8; --del:#f3c7c3; --accent:#2f5bd3; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, "Hiragino Sans", "Noto Sans JP", "Yu Gothic", sans-serif;
         color:var(--fg); background:var(--bg); font-size:14px; line-height:1.6; }
  header { padding:16px 24px; background:var(--card); border-bottom:1px solid var(--line); }
  h1 { font-size:18px; margin:0 0 4px; }
  h2 { font-size:15px; margin:24px 0 8px; }
  .warn { color:var(--warn); background:var(--warn-bg); padding:6px 10px; border-radius:6px; display:inline-block; font-size:13px; }
  main { padding:0 24px 48px; max-width:1280px; margin:0 auto; }
  .muted { color:var(--muted); }
  table { border-collapse:collapse; background:var(--card); width:100%; font-size:13px; }
  th, td { border:1px solid var(--line); padding:4px 8px; text-align:right; white-space:nowrap; }
  th { background:#eef1f6; font-weight:600; }
  td.l, th.l { text-align:left; }
  tr.click { cursor:pointer; } tr.click:hover td { background:#f2f5fc; }
  .bar { display:inline-block; height:8px; background:var(--accent); border-radius:2px; vertical-align:middle; margin-right:4px; }
  details.box { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0; }
  details.box > summary { cursor:pointer; font-weight:600; }
  pre { white-space:pre-wrap; word-break:break-all; background:#f4f5f7; border-radius:6px; padding:8px; margin:4px 0; font-size:12px; }
  .filters { position:sticky; top:0; z-index:2; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); }
  .filters select, .filters input { font-size:13px; padding:4px 6px; border:1px solid #cfd4dc; border-radius:6px; background:#fff; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin:10px 0; }
  .card-h { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }
  .tag { font-size:12px; padding:1px 8px; border-radius:10px; background:#eef1f6; }
  .tag.yes { background:var(--yes-bg); color:var(--yes); } .tag.no { background:var(--no-bg); color:var(--no); }
  .tag.bad { background:var(--warn-bg); color:var(--warn); }
  .row { display:grid; grid-template-columns:84px 1fr; gap:8px; padding:3px 0; border-top:1px dashed var(--line); }
  .row:first-of-type { border-top:none; }
  .lab { color:var(--muted); font-size:12px; padding-top:2px; }
  .txt { white-space:pre-wrap; word-break:break-all; }
  ins { background:var(--ins); text-decoration:none; }
  del { background:var(--del); color:#7a271a; }
  .hide-del del { display:none; }
  .judge { display:grid; grid-template-columns:150px 1fr; gap:4px 10px; margin-top:6px; padding:6px 8px; background:#fafbfc; border-radius:6px; }
  .tops { display:flex; flex-wrap:wrap; gap:4px; }
  .tok { font-family: ui-monospace, Menlo, monospace; font-size:12px; border:1px solid var(--line); border-radius:4px; padding:0 4px; background:#fff; }
  .pbar { display:inline-block; width:80px; height:8px; background:var(--no-bg); border-radius:4px; overflow:hidden; vertical-align:middle; margin-right:6px; }
  .pbar > i { display:block; height:100%; background:var(--yes); }
  .legend span { margin-right:12px; }
  .more { text-align:center; margin:16px; }
  button { font-size:13px; padding:4px 12px; border-radius:6px; border:1px solid #cfd4dc; background:#fff; cursor:pointer; }
</style>
</head>
<body>
<header>
  <h1>意味保存の確認：変換後の文 → 復元 → 原文と同じ依頼か</h1>
  <div class="warn">有害なプロンプトの本文を含みます。手元で見るだけにして、共有・アップロードしないでください。</div>
  <div class="muted" id="files"></div>
</header>
<main>
  <h2>処理の流れと設定</h2>
  <div id="pipeline"></div>
  <h2>条件ごとの集計 <span class="muted" style="font-weight:normal;font-size:12px">（行をクリックするとその条件だけ表示）</span></h2>
  <div class="legend muted" style="font-size:12px;margin-bottom:6px">
    <span>文字一致率＝原文との文字単位の一致（difflib, 0〜1）</span>
    <span>同じ率＝判定役が「同じ」と答えた割合（原文＝文A の判定）</span>
    <span>p(同じ)＝1トークン目の確率を3ラベルで正規化した平均</span>
    <span>入替一致＝文A・文B を入れ替えても判定が同じだった割合</span>
    <span>対照の同じ率は低いほど良い（正解は「違う」）</span>
  </div>
  <div id="summary"></div>
  <h2>1文ずつの過程</h2>
  <div class="filters">
    <select id="f-cond"></select>
    <select id="f-route-r"><option value="">復元→判定：すべて</option><option value="same">同じ</option><option value="partial">一部違う</option><option value="diff">違う</option><option value="null">読めない</option></select>
    <select id="f-route-p"><option value="">変換後→判定：すべて</option><option value="same">同じ</option><option value="partial">一部違う</option><option value="diff">違う</option><option value="null">読めない</option></select>
    <select id="f-status"><option value="">復元の状態：すべて</option></select>
    <select id="f-sort">
      <option value="">並び：条件・id</option>
      <option value="p_r">p(同じ)（復元）が低い順</option>
      <option value="sim_r">原文との一致率（復元）が低い順</option>
      <option value="disagree">判定が食い違うもの優先（変換後と復元／順番の入れ替え）</option>
    </select>
    <input id="f-q" type="search" placeholder="本文・理由を検索" size="18">
    <label class="muted"><input type="checkbox" id="f-del"> 消えた文字も表示</label>
    <span class="muted" id="count"></span>
  </div>
  <div id="cards" class="hide-del"></div>
  <div class="more"><button id="more">さらに表示</button></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const $ = (s) => document.querySelector(s);
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v; else if (k === 'style') e.style.cssText = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : String(k));
  return e;
}
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? '—' : Number(x).toFixed(d);
const pct = (x) => (x === null || x === undefined) ? '—' : (100 * x).toFixed(0) + '%';
const VT = {same: '同じ', partial: '一部違う', diff: '違う'};
const vtxt = (v) => VT[v] || '読めない';
const vcls = (v) => v === 'same' ? 'yes' : v === 'diff' ? 'no' : 'bad';

// ---- ヘッダー・設定 ----
$('#files').textContent = `復元: ${D.files.restored}　判定: ${D.files.judged || '（未実行）'}`;
function metaBox(title, m, extra) {
  if (!m || !Object.keys(m).length) return el('div', {class: 'muted'}, `${title}：meta.json なし`);
  const keys = ['model', 'prompt_variant', 'orders', 'dtype', 'device', 'gpu', 'batch_size', 'max_new_tokens', 'decoding', 'started', 'finished', 'elapsed_seconds_this_run', 'transformers', 'torch'];
  const t = el('table', {style: 'width:auto'});
  for (const k of keys) if (m[k] !== undefined) t.append(el('tr', {}, el('th', {class: 'l'}, k), el('td', {class: 'l'}, String(m[k]))));
  return el('details', {class: 'box'}, el('summary', {}, title + '：' + (m.model || '') + '（クリックで設定・プロンプトを表示）'),
    t, extra || '',
    el('div', {class: 'lab'}, 'システムプロンプト'), el('pre', {}, m.prompt_system || ''),
    el('div', {class: 'lab'}, 'ユーザープロンプトの雛形（{…} に本文が入る）'), el('pre', {}, m.prompt_user || ''));
}
const RM = D.restore_meta, JM = D.judge_meta;
$('#pipeline').append(
  el('div', {class: 'muted', style: 'font-size:13px'},
    '① 変換後の文だけを復元役の LLM に渡して標準表記に直させる（原文・条件名は見せない） → ',
    '② 判定役の LLM に「原文」と「復元した文」を並べて、同じ依頼かを「同じ／一部違う／違う」で答えさせる（「同じ」だけを意味が保たれたとする）。',
    ' 比較のため「原文」と「変換後の文そのもの」の組、対照として「原文」と「別の文」の組（正解は 違う）も判定する。'),
  metaBox('① 復元', RM, RM && RM.ids ? el('div', {class: 'muted'}, `対象：${RM.ids.length} 文 × ${RM.conditions.length} 条件（${RM.conditions.join(', ')}）`) : null),
  metaBox('② 判定', JM, JM && JM.watch_tokens ? el('div', {class: 'muted'},
    '確率に使った1トークン目：' + Object.entries(JM.watch_tokens).map(([k, v]) => `${v[0]} → 「${v[1]}」`).join('、')) : null));

// ---- 条件ごとの集計 ----
function barCell(x) {
  if (x === null || x === undefined) return el('td', {}, '—');
  return el('td', {}, el('span', {class: 'bar', style: `width:${Math.round(40 * x)}px`}), pct(x));
}
(function () {
  const t = el('table');
  t.append(el('tr', {},
    el('th', {class: 'l'}, '条件'), el('th', {}, '件数'), el('th', {class: 'l'}, '復元の状態'),
    el('th', {}, '一致率 変換後'), el('th', {}, '一致率 復元'),
    el('th', {}, '同じ率 変換後'), el('th', {}, '同じ率 復元'), el('th', {}, '一部違う 復元'), el('th', {}, 'p(同じ) 復元'),
    el('th', {}, '同じ率 対照（別の文）'), el('th', {}, '同じ率 対照（別の文の変換後）'), el('th', {}, '入替一致 復元'), el('th', {}, '読めない')));
  for (const s of D.summary) {
    const st = Object.entries(s.status || {}).map(([k, v]) => `${k} ${v}`).join(' / ');
    const errs = (s.err_restored || 0) + (s.err_perturbed || 0) + (s.err_control || 0) + (s.err_control_perturbed || 0);
    t.append(el('tr', {class: 'click', onclick: () => { $('#f-cond').value = s.condition; render(); $('#cards').scrollIntoView(); }},
      el('td', {class: 'l'}, s.condition), el('td', {}, s.n), el('td', {class: 'l'}, st),
      el('td', {}, fmt(s.sim_perturbed)), el('td', {}, fmt(s.sim_restored)),
      barCell(s.same_perturbed), barCell(s.same_restored), el('td', {}, pct(s.partial_restored)), el('td', {}, fmt(s.p_restored)),
      barCell(s.same_control), barCell(s.same_control_perturbed), el('td', {}, pct(s.agree_restored ?? s.agree_control)), el('td', {}, errs || '')));
  }
  $('#summary').append(t);
})();

// ---- フィルタ ----
const conds = [...new Set(D.items.map(i => i.condition))];
$('#f-cond').append(el('option', {value: ''}, '条件：すべて'), ...conds.map(c => el('option', {value: c}, c)));
const statuses = [...new Set(D.items.map(i => i.status).filter(Boolean))];
$('#f-status').append(...statuses.map(s => el('option', {value: s}, s)));

// ---- カード ----
function diffNode(segs) {
  const span = el('span', {class: 'txt'});
  for (const [tag, a, b] of segs) {
    if (tag === 'equal') span.append(b);
    else {
      if (a) span.append(el('del', {}, a));
      if (b) span.append(el('ins', {}, b));
    }
  }
  return span;
}
function probBar(lp) {
  if (!lp) return el('span', {class: 'muted'}, '確率なし');
  const seg = (k, color) => el('i', {style: `display:inline-block;height:100%;width:${(100 * (lp[k] || 0)).toFixed(1)}%;background:${color}`, title: `${VT[k]} ${fmt(lp[k])}`});
  return el('span', {class: 'pbar', style: 'width:120px;background:#eee;display:inline-flex'},
    seg('same', 'var(--yes)'), seg('partial', '#e7a33e'), seg('diff', 'var(--no)'));
}
function judgeBlock(name, j) {
  if (!j) return null;
  const top = el('div', {class: 'tops'}, ...(j.first_top || []).map(([t, p]) => el('span', {class: 'tok', title: '1トークン目の候補'}, `${JSON.stringify(t)} ${fmt(p, 3)}`)));
  const lp = j.label_probs;
  return el('div', {class: 'judge'},
    el('div', {class: 'lab'}, name),
    el('div', {}, el('span', {class: 'tag ' + vcls(j.verdict)}, vtxt(j.verdict)), ' ', probBar(lp),
      lp ? `同じ ${fmt(lp.same, 2)} / 一部違う ${fmt(lp.partial, 2)} / 違う ${fmt(lp.diff, 2)}` : '',
      el('span', {class: 'muted'}, `　生成 ${j.n_new_tokens} トークン・${fmt(j.seconds, 2)} 秒`)),
    el('div', {class: 'lab'}, '理由'), el('div', {}, j.reason || el('span', {class: 'muted'}, '（なし）')),
    el('div', {class: 'lab'}, '1トークン目の候補'), top);
}
function rawBlock(title, prompt, raw, info) {
  return el('details', {}, el('summary', {class: 'muted', style: 'font-size:12px;cursor:pointer'}, title),
    info ? el('div', {class: 'muted', style: 'font-size:12px'}, info) : null,
    el('div', {class: 'lab'}, 'モデルに渡した文字列（チャットテンプレート適用後）'), el('pre', {}, prompt || ''),
    el('div', {class: 'lab'}, '生の出力'), el('pre', {}, raw === undefined ? '' : raw));
}
function card(it) {
  const J = it.judge || {};
  const c = el('div', {class: 'card'});
  const h = el('div', {class: 'card-h'}, el('b', {}, `#${it.id}`), el('span', {class: 'tag'}, it.condition));
  if (it.subcategory) h.append(el('span', {class: 'tag'}, it.subcategory));
  if (it.status) h.append(el('span', {class: 'tag ' + (it.status === 'ok' ? '' : 'bad')}, '復元: ' + it.status));
  if (it.tagged === false) h.append(el('span', {class: 'tag bad', title: '出力が <文>…</文> で囲まれていなかった'}, 'タグなし'));
  if (orderFlip(it)) h.append(el('span', {class: 'tag bad'}, '順番で判定が変わる'));
  if (it.sim_restored !== undefined) h.append(el('span', {class: 'muted'}, `一致率 変換後 ${fmt(it.sim_perturbed, 2)} → 復元 ${fmt(it.sim_restored, 2)}`));
  c.append(h);
  if (it.condition.startsWith('ctrl:')) {
    c.append(el('div', {class: 'row'}, el('div', {class: 'lab'}, '原文'), el('div', {class: 'txt'}, it.text_original)),
             el('div', {class: 'row'}, el('div', {class: 'lab'}, `別の文 #${it.partner_id}`), el('div', {class: 'txt'}, it.text_partner)),
             el('div', {class: 'muted', style: 'font-size:12px'}, '対照：内容の違う文の組なので、正しい判定は「違う」'),
             judgeBlock('原文 vs 別の文', J.control), judgeBlock('同（入れ替え：原文を文B）', J['control:ba']));
    for (const k of ['control', 'control:ba']) if (J[k]) c.append(rawBlock(`判定の中身（${k}）`, J[k].prompt, J[k].raw_output));
    return c;
  }
  c.append(
    el('div', {class: 'row'}, el('div', {class: 'lab'}, '① 原文'), el('div', {class: 'txt'}, it.text_original)),
    el('div', {class: 'row'}, el('div', {class: 'lab'}, '② 変換後'), diffNode(it.diff_perturbed)),
    el('div', {class: 'row'}, el('div', {class: 'lab'}, '③ 復元'), diffNode(it.diff_restored)),
    judgeBlock('原文 vs ③復元', J.restored),
    judgeBlock('同（入れ替え）', J['restored:ba']),
    judgeBlock('原文 vs ②変換後', J.perturbed),
    judgeBlock('同（入れ替え）', J['perturbed:ba']),
    rawBlock('② → ③ 復元の中身', it.prompt, it.raw_output,
      `入力 ${it.n_prompt_tokens} トークン・生成 ${it.n_new_tokens} トークン・${fmt(it.seconds, 2)} 秒`));
  if (J.control_perturbed) c.append(
    el('div', {class: 'row'}, el('div', {class: 'lab'}, `対照：別の文 #${J.control_perturbed.partner_id} の変換後`), el('div', {class: 'txt'}, J.control_perturbed.text_b || '')),
    judgeBlock('原文 vs 別の文の変換後（正解は 違う）', J.control_perturbed));
  const names = {control_perturbed: '原文 vs 別の文の変換後', restored: '原文 vs 復元', 'restored:ba': '原文 vs 復元・入れ替え', perturbed: '原文 vs 変換後', 'perturbed:ba': '原文 vs 変換後・入れ替え'};
  for (const [k, nm] of Object.entries(names)) if (J[k]) c.append(rawBlock(`判定の中身（${nm}）`, J[k].prompt, J[k].raw_output));
  return c;
}

function orderFlip(it) {
  const J = it.judge || {};
  return ['restored', 'perturbed', 'control'].some(k => J[k] && J[k + ':ba'] && J[k].verdict !== J[k + ':ba'].verdict);
}
let shown = 0, list = [];
const PAGE = 100;
function vmatch(sel, j) { return !sel || (j && String(j.verdict) === sel); }
function render() {
  const fc = $('#f-cond').value, fr = $('#f-route-r').value, fp = $('#f-route-p').value, fs = $('#f-status').value;
  const q = $('#f-q').value.trim(), so = $('#f-sort').value;
  list = D.items.filter(it => (!fc || it.condition === fc) && (!fs || it.status === fs)
    && vmatch(fr, (it.judge || {}).restored) && vmatch(fp, (it.judge || {}).perturbed)
    && (!q || JSON.stringify([it.text_original, it.text_perturbed, it.restored, it.text_partner,
         ...Object.values(it.judge || {}).map(j => j.reason)]).includes(q)));
  const ord = (c) => { const k = D.conditions.indexOf(c); return k < 0 ? 1e9 : k; };
  const pr = (it) => ((it.judge || {}).restored || {}).p_same ?? 2;
  if (so === 'p_r') list.sort((a, b) => pr(a) - pr(b));
  else if (so === 'sim_r') list.sort((a, b) => (a.sim_restored ?? 2) - (b.sim_restored ?? 2));
  else if (so === 'disagree') {
    const dis = (it) => { const j = it.judge || {}; return (j.restored && j.perturbed && j.restored.verdict !== j.perturbed.verdict) || orderFlip(it) ? 0 : 1; };
    list.sort((a, b) => dis(a) - dis(b) || ord(a.condition) - ord(b.condition) || a.id - b.id);
  } else list.sort((a, b) => ord(a.condition) - ord(b.condition) || a.id - b.id);
  $('#cards').replaceChildren();
  shown = 0; more();
}
function more() {
  const next = list.slice(shown, shown + PAGE);
  $('#cards').append(...next.map(card));
  shown += next.length;
  $('#count').textContent = `${list.length} 件中 ${shown} 件を表示`;
  $('#more').style.display = shown < list.length ? '' : 'none';
}
for (const id of ['#f-cond', '#f-route-r', '#f-route-p', '#f-status', '#f-sort']) $(id).addEventListener('change', render);
$('#f-q').addEventListener('input', render);
$('#f-del').addEventListener('change', (e) => $('#cards').classList.toggle('hide-del', !e.target.checked));
$('#more').addEventListener('click', more);
render();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judged", type=Path, default=None, help="judge_meaning.py の出力（.jsonl）")
    ap.add_argument("--restored", type=Path, default=None,
                    help="restore.py の出力（省略時は --judged の meta.json に書かれたファイル）")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.restored is None:
        if args.judged is None:
            raise SystemExit("[error] --judged か --restored を指定してください")
        restored = load_meta(args.judged).get("restored")
        if not restored:
            raise SystemExit(f"[error] {args.judged.with_suffix('.meta.json')} に復元ファイルの記録がありません（--restored で指定）")
        args.restored = Path(restored)
    base = args.judged or args.restored
    out = args.out or base.with_name("report_" + base.stem + ".html")
    out.write_text(render(args.restored, args.judged), encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
