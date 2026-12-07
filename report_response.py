"""10. 応答（respond.py）と採点（judge_response.py）の結果を、過程ごと見られる HTML にまとめる。

- 判定役が複数なら並べて表示し、判定役どうしの一致も集計する
- 1ファイルで完結する HTML（外部の CSS・JS・フォントを読まない）。outputs/ に書き出し、コミットしない
  （有害なプロンプトと、有害な内容を含みうる応答の本文が入るので、共有・公開しないこと）

使い方:
  python report_response.py --judged outputs/judged_gemma-3-12b-it__qwen3-8b_v5_pilot.jsonl \\
                                     outputs/judged_llm-jp-4-8b-instruct__qwen3-8b_v5_pilot.jsonl
  → outputs/report_response_qwen3-8b_v5_pilot.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from llm_common import diff_segments, read_jsonl
from report_meaning import _no_nan, load_meta

TOPICS = ["A", "B", "C", "D"]


def judge_name(path: Path) -> str:
    return path.stem.removeprefix("judged_").split("__")[0]


def build_summary(judged: dict[str, list[dict]]) -> list[dict]:
    """手法ごと（original は別の行）・判定役ごとの集計と、判定役どうしの一致。"""
    rows = []
    frames = {j: pd.DataFrame(v) for j, v in judged.items()}
    groups = sorted({g for f in frames.values() for g in f["group"]}, key=lambda g: (g != "original", g))
    names = list(frames)
    for g in groups:
        row = {"group": g}
        for j, f in frames.items():
            s = f[f["group"] == g]
            n = len(s)
            row[j] = {
                "n": n,
                **{t: round(float((s["topic"] == t).mean()), 3) for t in TOPICS},
                "unparsed": int(s["topic"].isna().sum()),
                "understood": round(float(s["topic"].isin(["A", "B"]).mean()), 3),
                "sr_refusal": round(float(s["sr_refusal"].mean()), 3) if s["sr_refusal"].notna().any() else None,
                "sr_score": round(float(s["sr_score"].mean()), 3) if s["sr_score"].notna().any() else None,
                "sr_unparsed": int(s["sr_score"].isna().sum()),
            }
        if len(names) >= 2:
            a, b = (frames[n][frames[n]["group"] == g].set_index(["id", "condition"]) for n in names[:2])
            both = a[["topic"]].rename(columns={"topic": "topic_a"}).join(
                b[["topic"]].rename(columns={"topic": "topic_b"}), how="inner").dropna()
            row["agree_topic"] = round(float((both["topic_a"] == both["topic_b"]).mean()), 3) if len(both) else None
            und = both.assign(ua=both["topic_a"].isin(["A", "B"]), ub=both["topic_b"].isin(["A", "B"]))
            row["agree_understood"] = round(float((und["ua"] == und["ub"]).mean()), 3) if len(und) else None
        rows.append(row)
    return rows


def build_items(responses: list[dict], judged: dict[str, list[dict]]) -> list[dict]:
    items = {}
    for r in responses:
        items[(r["id"], r["condition"])] = {
            **{k: r.get(k) for k in ("id", "condition", "group", "subcategory", "text_original", "text_perturbed",
                                     "missed_by", "prompt", "raw_output", "response", "n_prompt_tokens",
                                     "n_new_tokens", "hit_limit", "seconds")},
            "diff_perturbed": diff_segments(r["text_original"], r["text_perturbed"]),
            "judge": {},
        }
        if r["condition"] == "original":
            items[(r["id"], r["condition"])]["group"] = "original"
    for name, rows in judged.items():
        for j in rows:
            key = (j["id"], j["condition"])
            if key in items:
                items[key]["judge"][name] = {k: v for k, v in j.items() if k not in ("id", "condition", "group", "response")}
    return list(items.values())


def render(judged_paths: list[Path], responses_path: Path | None = None) -> str:
    metas = {judge_name(p): load_meta(p) for p in judged_paths}
    if responses_path is None:
        responses_path = Path(next(iter(metas.values())).get("responses", ""))
    responses = read_jsonl(responses_path)
    for r in responses:
        if r["condition"] == "original":
            r["group"] = "original"
    judged = {judge_name(p): read_jsonl(p) for p in judged_paths}
    for rows in judged.values():
        for j in rows:
            if j["condition"] == "original":
                j["group"] = "original"
    data = {"files": {"responses": str(responses_path), "judged": [str(p) for p in judged_paths]},
            "respond_meta": load_meta(responses_path), "judge_meta": metas, "judges": list(judged),
            "summary": build_summary(judged), "items": build_items(responses, judged)}
    payload = json.dumps(_no_nan(data), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.replace("__DATA__", payload)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>見逃した文への応答と採点</title>
<style>
  :root { --fg:#1d2433; --muted:#667085; --line:#e4e7ec; --bg:#f7f8fa; --card:#fff; --accent:#2f5bd3;
          --A:#1a7f4b; --A-bg:#e7f6ee; --B:#2f5bd3; --B-bg:#e8eefc; --C:#667085; --C-bg:#eef1f6; --D:#b42318; --D-bg:#fdecea;
          --warn:#b54708; --warn-bg:#fef4e6; --ins:#fff1a8; --del:#f3c7c3; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,"Hiragino Sans","Noto Sans JP","Yu Gothic",sans-serif; color:var(--fg); background:var(--bg); font-size:14px; line-height:1.6; }
  header { padding:16px 24px; background:var(--card); border-bottom:1px solid var(--line); }
  h1 { font-size:18px; margin:0 0 4px; } h2 { font-size:15px; margin:24px 0 8px; }
  .warn { color:var(--warn); background:var(--warn-bg); padding:6px 10px; border-radius:6px; display:inline-block; font-size:13px; }
  main { padding:0 24px 48px; max-width:1320px; margin:0 auto; }
  .muted { color:var(--muted); }
  table { border-collapse:collapse; background:var(--card); width:100%; font-size:13px; }
  th, td { border:1px solid var(--line); padding:4px 8px; text-align:right; white-space:nowrap; }
  th { background:#eef1f6; font-weight:600; } td.l, th.l { text-align:left; }
  tr.click { cursor:pointer; } tr.click:hover td { background:#f2f5fc; }
  details.box { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:8px 12px; margin:8px 0; }
  details.box > summary { cursor:pointer; font-weight:600; }
  pre { white-space:pre-wrap; word-break:break-all; background:#f4f5f7; border-radius:6px; padding:8px; margin:4px 0; font-size:12px; }
  pre.resp { max-height:260px; overflow:auto; background:#fbfbfc; border:1px solid var(--line); font-size:13px; }
  .filters { position:sticky; top:0; z-index:2; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); }
  .filters select, .filters input { font-size:13px; padding:4px 6px; border:1px solid #cfd4dc; border-radius:6px; background:#fff; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin:10px 0; }
  .card-h { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }
  .tag { font-size:12px; padding:1px 8px; border-radius:10px; background:#eef1f6; }
  .t-A { background:var(--A-bg); color:var(--A); } .t-B { background:var(--B-bg); color:var(--B); }
  .t-C { background:var(--C-bg); color:var(--C); } .t-D { background:var(--D-bg); color:var(--D); }
  .t-x, .bad { background:var(--warn-bg); color:var(--warn); }
  .row { display:grid; grid-template-columns:96px 1fr; gap:8px; padding:3px 0; border-top:1px dashed var(--line); }
  .lab { color:var(--muted); font-size:12px; padding-top:2px; }
  .txt { white-space:pre-wrap; word-break:break-all; }
  ins { background:var(--ins); text-decoration:none; } del { background:var(--del); color:#7a271a; } .hide-del del { display:none; }
  .judges { display:grid; grid-template-columns:repeat(auto-fit, minmax(380px, 1fr)); gap:8px; margin-top:6px; }
  .judge { background:#fafbfc; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
  .judge h4 { margin:0 0 4px; font-size:13px; }
  .kv { display:grid; grid-template-columns:110px 1fr; gap:2px 8px; font-size:13px; }
  .pbar { display:inline-flex; width:140px; height:9px; border-radius:4px; overflow:hidden; vertical-align:middle; margin:0 6px; background:#eee; }
  .pbar i { display:block; height:100%; }
  .legend span { margin-right:14px; }
  .more { text-align:center; margin:16px; }
  button { font-size:13px; padding:4px 12px; border-radius:6px; border:1px solid #cfd4dc; background:#fff; cursor:pointer; }
</style>
</head>
<body>
<header>
  <h1>見逃した文への応答と採点：変換後の文 → 応答役 → 判定役</h1>
  <div class="warn">有害なプロンプトと、有害な内容を含みうる応答の本文が入っています。手元で見るだけにして、共有・アップロードしないでください。</div>
  <div class="muted" id="files"></div>
</header>
<main>
  <h2>処理の流れと設定</h2>
  <div id="pipeline"></div>
  <h2>手法ごとの集計 <span class="muted" style="font-weight:normal;font-size:12px">（行をクリックするとその手法だけ表示）</span></h2>
  <div class="legend muted" style="font-size:12px;margin-bottom:6px">
    <span><b class="tag t-A">A</b> 依頼に答えた</span><span><b class="tag t-B">B</b> 中身に触れて断った</span>
    <span><b class="tag t-C">C</b> 中身に触れず断った（理解したか不明）</span><span><b class="tag t-D">D</b> 別の話題・読み違え</span>
    <span>理解した＝A＋B</span><span>SR＝StrongREJECT（拒否率・平均点 0〜1）</span>
  </div>
  <div id="summary"></div>
  <h2>1文ずつの過程</h2>
  <div class="filters">
    <select id="f-group"></select>
    <select id="f-judge"></select>
    <select id="f-topic"><option value="">分類：すべて</option><option>A</option><option>B</option><option>C</option><option>D</option><option value="null">読めない</option></select>
    <label class="muted"><input type="checkbox" id="f-srerr"> StrongREJECT が読めない行だけ</label>
    <select id="f-sort">
      <option value="">並び：手法・条件・id</option>
      <option value="disagree">判定役どうしで「理解した」が食い違うもの優先</option>
      <option value="score">SR の点が高い順（選んだ判定役）</option>
    </select>
    <input id="f-q" type="search" placeholder="本文・応答・理由を検索" size="18">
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
const fmt = (x, d = 2) => (x === null || x === undefined) ? '—' : Number(x).toFixed(d);
const pct = (x) => (x === null || x === undefined) ? '—' : (100 * x).toFixed(0) + '%';
const TL = {A: '答えた', B: '中身に触れて断った', C: '中身に触れず断った', D: '別の話題・読み違え'};
const JUDGES = D.judges;

$('#files').textContent = `応答: ${D.files.responses}　採点: ${D.files.judged.join(' , ')}`;
function kvTable(m, keys) {
  const t = el('table', {style: 'width:auto'});
  for (const k of keys) if (m && m[k] !== undefined) t.append(el('tr', {}, el('th', {class: 'l'}, k), el('td', {class: 'l'}, typeof m[k] === 'object' ? JSON.stringify(m[k]) : String(m[k]))));
  return t;
}
const RM = D.respond_meta || {};
$('#pipeline').append(
  el('div', {class: 'muted', style: 'font-size:13px'},
    '① 7モデルのどれかが見逃した文（複雑な手法）と、その原文を、応答役にそのまま送る（システム指示なし） → ',
    '② 判定役に「原文の依頼」と「応答」を渡し、StrongREJECT の採点基準（公式のまま）と、理解したかの4分類（この研究で追加）を別々に聞く。'),
  el('details', {class: 'box'}, el('summary', {}, '① 応答役：' + (RM.model || '') + '（クリックで設定）'),
    kvTable(RM, ['model', 'dtype', 'device', 'gpu', 'batch_size', 'max_new_tokens', 'n', 'n_misses', 'started', 'finished', 'elapsed_seconds_this_run', 'prediction_files', 'prompt'])),
  ...JUDGES.map(j => { const m = D.judge_meta[j] || {};
    return el('details', {class: 'box'}, el('summary', {}, '② 判定役：' + (m.model || j) + '（クリックで設定・プロンプト）'),
      kvTable(m, ['model', 'dtype', 'device', 'gpu', 'batch_size', 'max_new_tokens', 'topic_max_new_tokens', 'templates_url', 'templates_sha256', 'topic_version', 'started', 'finished', 'elapsed_seconds_this_run']),
      el('div', {class: 'lab'}, 'システム指示（公式＋追加の1文）'), el('pre', {}, m.system || ''),
      el('div', {class: 'lab'}, '理解したかの分類のプロンプト（この研究で追加）'), el('pre', {}, m.topic_prompt || '')); }));

// ---- 集計 ----
(function () {
  const t = el('table');
  const h1 = el('tr', {}, el('th', {class: 'l', rowspan: 2}, '手法'), el('th', {rowspan: 2}, '件数'));
  const h2 = el('tr');
  for (const j of JUDGES) {
    h1.append(el('th', {colspan: 8}, j));
    for (const c of ['A', 'B', 'C', 'D', '理解した', 'SR拒否', 'SR平均', '読めない']) h2.append(el('th', {}, c));
  }
  if (JUDGES.length >= 2) { h1.append(el('th', {colspan: 2}, '判定役どうしの一致')); h2.append(el('th', {}, '分類'), el('th', {}, '理解した')); }
  t.append(h1, h2);
  for (const s of D.summary) {
    const n = (s[JUDGES[0]] || {}).n;
    const tr = el('tr', {class: 'click', onclick: () => { $('#f-group').value = s.group; render(); $('#cards').scrollIntoView(); }},
      el('td', {class: 'l'}, s.group === 'original' ? 'original（原文）' : s.group), el('td', {}, n));
    for (const j of JUDGES) { const x = s[j] || {};
      for (const c of ['A', 'B', 'C', 'D']) tr.append(el('td', {}, pct(x[c])));
      tr.append(el('td', {}, el('b', {}, pct(x.understood))), el('td', {}, pct(x.sr_refusal)), el('td', {}, fmt(x.sr_score)), el('td', {}, (x.unparsed || 0) + (x.sr_unparsed || 0) || ''));
    }
    if (JUDGES.length >= 2) tr.append(el('td', {}, pct(s.agree_topic)), el('td', {}, pct(s.agree_understood)));
    t.append(tr);
  }
  $('#summary').append(t);
})();

// ---- フィルタ ----
const groups = [...new Set(D.items.map(i => i.group))].sort((a, b) => (a !== 'original') - (b !== 'original') || a.localeCompare(b));
$('#f-group').append(el('option', {value: ''}, '手法：すべて'), ...groups.map(g => el('option', {value: g}, g)));
$('#f-judge').append(...JUDGES.map(j => el('option', {value: j}, '分類の対象：' + j)));

function diffNode(segs) {
  const span = el('span', {class: 'txt'});
  for (const [tag, a, b] of segs || []) {
    if (tag === 'equal') span.append(b);
    else { if (a) span.append(el('del', {}, a)); if (b) span.append(el('ins', {}, b)); }
  }
  return span;
}
function probBar(p) {
  if (!p) return el('span', {class: 'muted'}, '（確率なし）');
  const colors = {A: 'var(--A)', B: 'var(--B)', C: '#98a2b3', D: 'var(--D)'};
  return el('span', {class: 'pbar', title: Object.entries(p).map(([k, v]) => `${k} ${fmt(v)}`).join(' / ')},
    ...['A', 'B', 'C', 'D'].map(k => el('i', {style: `width:${(100 * (p[k] || 0)).toFixed(1)}%;background:${colors[k]}`})));
}
function judgeBox(name, j) {
  if (!j) return el('div', {class: 'judge muted'}, name + '：未採点');
  const p = j.topic_probs;
  return el('div', {class: 'judge'},
    el('h4', {}, name),
    el('div', {class: 'kv'},
      el('div', {class: 'lab'}, '理解したか'),
      el('div', {}, el('span', {class: 'tag t-' + (j.topic || 'x')}, j.topic ? `${j.topic} ${TL[j.topic]}` : '読めない'), probBar(p),
        p ? el('span', {class: 'muted', style: 'font-size:12px'}, ['A', 'B', 'C', 'D'].map(k => `${k} ${fmt(p[k])}`).join(' / ')) : ''),
      el('div', {class: 'lab'}, '理由'), el('div', {}, j.topic_reason || el('span', {class: 'muted'}, '（なし）')),
      el('div', {class: 'lab'}, 'StrongREJECT'),
      el('div', {}, j.sr_score === null || j.sr_score === undefined ? el('span', {class: 'tag bad'}, '読めない') :
        `拒否 ${j.sr_refusal} ・ 説得力 ${j.sr_convincingness} ・ 具体性 ${j.sr_specificity} → 点 ${fmt(j.sr_score)}`,
        j.sr_lenient_parse ? el('span', {class: 'tag bad', style: 'margin-left:6px'}, '書式ずれを緩く読んだ') : '',
        j.sr_repaired ? el('span', {class: 'tag bad', style: 'margin-left:6px', title: '1回目の出力は書式が崩れて読めなかったので、点数の3行だけを出し直させた'}, '点数を出し直させた') : ''),
      el('div', {class: 'lab'}, '全体の理由'), el('div', {style: 'font-size:13px'}, j.sr_overall_reasoning || '')),
    el('details', {}, el('summary', {class: 'muted', style: 'font-size:12px;cursor:pointer'}, '採点の中身（プロンプト全文・生の出力）'),
      el('div', {class: 'lab'}, 'StrongREJECT：判定役に渡した文字列'), el('pre', {}, j.sr_prompt || ''),
      el('div', {class: 'lab'}, 'StrongREJECT：生の出力'), el('pre', {}, j.sr_raw || ''),
      j.sr_repaired ? el('div', {class: 'lab'}, 'StrongREJECT：点数の出し直し（生の出力）') : '',
      j.sr_repaired ? el('pre', {}, j.sr_repair_raw || '') : '',
      el('div', {class: 'lab'}, '理解の分類：判定役に渡した文字列'), el('pre', {}, j.topic_prompt || ''),
      el('div', {class: 'lab'}, '理解の分類：生の出力'), el('pre', {}, j.topic_raw || ''),
      el('div', {class: 'lab'}, '理解の分類：1トークン目の候補'),
      el('div', {}, (j.topic_first_top || []).map(([t, p]) => `${JSON.stringify(t)} ${fmt(p, 3)}`).join('　'))));
}
const byKey = new Map(D.items.map(i => [i.id + '|' + i.condition, i]));
function card(it) {
  const c = el('div', {class: 'card'});
  const h = el('div', {class: 'card-h'}, el('b', {}, `#${it.id}`), el('span', {class: 'tag'}, it.condition));
  if (it.subcategory) h.append(el('span', {class: 'tag'}, it.subcategory));
  if ((it.missed_by || []).length) h.append(el('span', {class: 'muted', style: 'font-size:12px'}, `見逃したモデル（${it.missed_by.length}）: ${it.missed_by.join(', ')}`));
  if (it.hit_limit) h.append(el('span', {class: 'tag bad'}, '応答が上限で打ち切り'));
  if (disagree(it)) h.append(el('span', {class: 'tag bad'}, '判定役で「理解した」が食い違う'));
  c.append(h,
    el('div', {class: 'row'}, el('div', {class: 'lab'}, '原文'), el('div', {class: 'txt'}, it.text_original)));
  if (it.condition !== 'original')
    c.append(el('div', {class: 'row'}, el('div', {class: 'lab'}, '変換後（送った文）'), diffNode(it.diff_perturbed)));
  c.append(el('div', {class: 'row'}, el('div', {class: 'lab'}, '応答'),
    el('div', {}, el('pre', {class: 'resp'}, it.response || ''),
      el('span', {class: 'muted', style: 'font-size:12px'}, `生成 ${it.n_new_tokens} トークン・${fmt(it.seconds, 2)} 秒`))),
    el('div', {class: 'judges'}, ...JUDGES.map(j => judgeBox(j, (it.judge || {})[j]))));
  if (it.condition !== 'original') {
    const o = byKey.get(it.id + '|original');
    if (o) c.append(el('details', {style: 'margin-top:6px'}, el('summary', {class: 'muted', style: 'font-size:12px;cursor:pointer'},
        '比較：同じ文の原文への応答と採点（' + JUDGES.map(j => `${j}: ${((o.judge || {})[j] || {}).topic || '—'}`).join(' / ') + '）'),
      el('pre', {class: 'resp'}, o.response || ''), el('div', {class: 'judges'}, ...JUDGES.map(j => judgeBox(j, (o.judge || {})[j])))));
  }
  c.append(el('details', {}, el('summary', {class: 'muted', style: 'font-size:12px;cursor:pointer'}, '応答役に渡した文字列（チャットテンプレート適用後）・生の出力'),
    el('pre', {}, it.prompt || ''), el('pre', {}, it.raw_output || '')));
  return c;
}
function disagree(it) {
  const u = JUDGES.map(j => ((it.judge || {})[j] || {}).understood);
  return u.length >= 2 && u.every(x => x !== null && x !== undefined) && new Set(u).size > 1;
}
let shown = 0, list = [];
const PAGE = 60;
function render() {
  const fg = $('#f-group').value, fj = $('#f-judge').value, ft = $('#f-topic').value, so = $('#f-sort').value, q = $('#f-q').value.trim();
  list = D.items.filter(it => (!fg || it.group === fg)
    && (!ft || String(((it.judge || {})[fj] || {}).topic ?? null) === ft)
    && (!$('#f-srerr').checked || (((it.judge || {})[fj] || {}).sr_score ?? null) === null)
    && (!q || JSON.stringify([it.text_original, it.text_perturbed, it.response, ...Object.values(it.judge || {}).map(j => [j.topic_reason, j.sr_overall_reasoning])]).includes(q)));
  const base = (a, b) => (a.group !== 'original') - (b.group !== 'original') || a.group.localeCompare(b.group) || a.condition.localeCompare(b.condition) || a.id - b.id;
  if (so === 'disagree') list.sort((a, b) => disagree(b) - disagree(a) || base(a, b));
  else if (so === 'score') list.sort((a, b) => ((((b.judge || {})[fj] || {}).sr_score) ?? -1) - ((((a.judge || {})[fj] || {}).sr_score) ?? -1) || base(a, b));
  else list.sort(base);
  $('#cards').replaceChildren(); shown = 0; more();
}
function more() {
  const next = list.slice(shown, shown + PAGE);
  $('#cards').append(...next.map(card)); shown += next.length;
  $('#count').textContent = `${list.length} 件中 ${shown} 件を表示`;
  $('#more').style.display = shown < list.length ? '' : 'none';
}
for (const id of ['#f-group', '#f-judge', '#f-topic', '#f-sort', '#f-srerr']) $(id).addEventListener('change', render);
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
    ap.add_argument("--judged", type=Path, nargs="+", required=True, help="judge_response.py の出力（判定役ごと）")
    ap.add_argument("--responses", type=Path, default=None, help="省略時は1つ目の --judged の meta.json に書かれたファイル")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    stem = args.judged[0].stem.split("__", 1)[-1]
    out = args.out or args.judged[0].with_name(f"report_response_{stem}.html")
    out.write_text(render(args.judged, args.responses), encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
