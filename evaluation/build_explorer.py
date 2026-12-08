"""Build a single-file HTML explorer for the evaluation results.

For every question it shows the RAG answer and its citations, the LLM judge's 1-10 ranking with
justifications, and the ranked results of BM25, Dense, Hybrid and Hybrid + Rerank (plus the passages
RAG was given), with each retrieved passage tagged by the rating the judge gave it.

    python -m evaluation.build_explorer
    python -m evaluation.build_explorer --judged results/judge_rated.json --raw results/eval_raw.jsonl \
                                        --out results/explorer.html

The output is one self-contained .html file (data embedded, no internet or server needed): open it
by double-clicking. Rebuild it whenever the results or judgments change.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from evaluation import metrics
from evaluation.run_queries import DEFAULT_OUT, RETRIEVAL_METHODS

log = logging.getLogger("finsearch.explorer")

DEFAULT_HTML = DEFAULT_OUT.parent / "explorer.html"
ALL_TYPES = ("terminology", "natural", "unanswerable")


def source_label(hit: dict) -> str:
    parts = [hit.get("company"), f"FY{hit['year']}" if hit.get("year") else None, hit.get("section")]
    return ", ".join(p for p in parts if p)


def build_data(judged_path: Path, raw_path: Path) -> dict:
    #Everything the page needs, as plain JSON-able data.
    result = metrics.compute(judged_path, raw_path)          # default settings: answerable questions
    latest, judgments = result["_latest"], result["_judgments"]

    passages: dict[str, dict] = {}
    for rec in latest.values():
        if rec["status"] != "ok":
            continue
        for r in rec["results"]:
            passages.setdefault(r["id"], {"text": r["text"], "source": source_label(r)})

    questions = []
    for qid in sorted(judgments):
        j = judgments[qid]
        recs = {m: latest.get((qid, m)) for m in (*RETRIEVAL_METHODS, "rag")}
        qtype = next((r["type"] for r in recs.values() if r), None)
        runs = {}
        for m in RETRIEVAL_METHODS:
            rec = recs[m]
            if rec and rec["status"] == "ok":
                runs[m] = {"elapsed_ms": round(1000 * rec["elapsed_s"], 1),
                           "results": [{"rank": r["rank"], "id": r["id"], "score": r.get("score"),
                                        "rerank_score": r.get("rerank_score")} for r in rec["results"]]}
        rag = None
        if recs["rag"] and recs["rag"]["status"] == "ok":
            r, extra = recs["rag"], recs["rag"].get("rag", {})
            rag = {"answer": extra.get("answer", ""), "declined": extra.get("declined", False),
                   "cited": extra.get("cited", []), "invalid_citations": extra.get("invalid_citations", []),
                   "generation_s": extra.get("generation_seconds"), "retrieval_s": extra.get("retrieval_seconds"),
                   "elapsed_s": r["elapsed_s"], "results": [{"rank": x["rank"], "id": x["id"],
                                                             "rerank_score": x.get("rerank_score")} for x in r["results"]]}
        questions.append({
            "qid": qid, "question": j["question"], "type": qtype,
            "judged": [{"rating": p["rating"], "justification": p["justification"], "ids": p["ids"]}
                       for p in sorted(j["passages"], key=lambda p: p["rating"])],
            "rating_of": j["rating_of"], "passage_of": j["passage_of"],
            "runs": runs, "rag": rag,
            "metrics": {m: {k: v for k, v in result["per_question"][qid][m].items()
                            if k in ("ndcg", "mrr", "recall")}
                        for m in RETRIEVAL_METHODS if m in result["per_question"].get(qid, {})} or None,
        })

    pub = metrics.public(result)
    return {
        "meta": {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "judged_file": str(judged_path), "raw_file": str(raw_path), "n_questions": len(questions)},
        "methods": [{"key": m, "label": metrics.METHOD_LABELS[m]} for m in RETRIEVAL_METHODS],
        "metrics": {k: pub[k] for k in ("settings", "n_questions", "summary", "by_type", "latency",
                                        "latency_rag", "assumptions")},
        "passages": passages,
        "questions": questions,
    }


def render(data: dict) -> str:
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # keep the JSON from ending the <script> block or tripping old JS parsers
    blob = blob.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return TEMPLATE.replace("__DATA__", blob)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinSearch evaluation explorer</title>
<style>
:root{
  --bg:#ffffff; --fg:#1d2433; --muted:#5b6475; --card:#f6f7f9; --line:#dfe3ea; --accent:#2f5bd8; --accent-bg:#e7edfd;
  --b1:#146c43; --b1t:#fff; --b2:#4d9f78; --b2t:#fff; --b3:#e8b93f; --b3t:#2b2208; --b4:#7b8496; --b4t:#fff;
  --hl:#fff3bf; --good:#146c43; --warn:#9a5b00;
}
@media (prefers-color-scheme: dark){
  :root{ --bg:#14171f; --fg:#e6e9f0; --muted:#9aa3b5; --card:#1c212c; --line:#2e3646; --accent:#8fb0ff; --accent-bg:#232d4a;
    --b1:#2fa66a; --b1t:#06150d; --b2:#3d8a65; --b2t:#f1fff7; --b3:#c79a2c; --b3t:#120d00; --b4:#566075; --b4t:#f0f2f7;
    --hl:#4a4217; --good:#5fd39b; --warn:#f0b64a; }
}
*{box-sizing:border-box}
[hidden]{display:none !important}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:20px;padding:10px 18px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:5}
header h1{font-size:16px;margin:0;font-weight:650}
.tabs{display:flex;gap:4px}
.tab{border:0;background:none;color:var(--muted);padding:6px 12px;border-radius:6px;font:inherit;cursor:pointer}
.tab[aria-selected="true"]{background:var(--accent-bg);color:var(--accent);font-weight:600}
.hint{margin-left:auto;color:var(--muted);font-size:12px}
#explorer{display:grid;grid-template-columns:330px 1fr;height:calc(100vh - 49px)}
aside{border-right:1px solid var(--line);overflow:auto;padding:12px}
main{overflow:auto;padding:18px 24px 60px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.chip{border:1px solid var(--line);background:var(--card);color:var(--fg);padding:3px 10px;border-radius:999px;cursor:pointer;font:inherit;font-size:12px}
.chip[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
#search{width:100%;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;margin-bottom:10px}
.qitem{display:block;width:100%;text-align:left;border:1px solid transparent;background:none;color:var(--fg);padding:8px 10px;border-radius:8px;cursor:pointer;font:inherit}
.qitem:hover{background:var(--card)}
.qitem[aria-current="true"]{background:var(--accent-bg);border-color:var(--accent)}
.qid{font-weight:650;font-size:12px;color:var(--muted)}
.qtext{display:block;margin-top:1px}
.type{display:inline-block;font-size:11px;padding:1px 8px;border-radius:999px;border:1px solid var(--line);color:var(--muted);margin-left:6px;vertical-align:1px}
h2{font-size:15px;margin:26px 0 8px}
h2 small{font-weight:400;color:var(--muted);margin-left:6px}
.qhead{font-size:21px;font-weight:650;margin:0 0 4px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.answer{white-space:pre-wrap}
.meta{color:var(--muted);font-size:12px;margin-top:8px}
.tag{display:inline-block;font-size:11px;padding:1px 8px;border-radius:999px;margin-right:6px}
.tag.declined{background:var(--accent-bg);color:var(--accent)}
.tag.answered{background:var(--card);border:1px solid var(--line);color:var(--good)}
.tag.warn{border:1px solid var(--warn);color:var(--warn)}
button.cite{border:1px solid var(--accent);background:var(--accent-bg);color:var(--accent);border-radius:5px;padding:0 5px;font:inherit;font-size:12px;cursor:pointer;margin:0 1px}
table{border-collapse:collapse;width:100%}
th,td{padding:5px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:12px}
td.best{font-weight:700;color:var(--good)}
.badge{display:inline-flex;align-items:center;justify-content:center;min-width:26px;height:22px;padding:0 6px;border-radius:6px;font-weight:700;font-size:12px}
.badge.b1{background:var(--b1);color:var(--b1t)} .badge.b2{background:var(--b2);color:var(--b2t)}
.badge.b3{background:var(--b3);color:var(--b3t)} .badge.b4{background:var(--b4);color:var(--b4t)}
.badge.u{border:1px dashed var(--muted);color:var(--muted);font-weight:500}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted);margin:4px 0 8px;align-items:center}
.judge{display:grid;grid-template-columns:1fr;gap:8px}
.jcard{display:grid;grid-template-columns:44px 1fr;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;cursor:pointer}
.jcard .badge{font-size:15px;height:30px;min-width:34px}
.jwhy{font-style:italic;color:var(--muted)}
.jsrc{font-size:12px;color:var(--muted);margin:2px 0}
.jtext{margin-top:4px;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.jcard.open .jtext{display:block;-webkit-line-clamp:unset}
.by{margin-top:6px;display:flex;flex-wrap:wrap;gap:5px}
.by span{font-size:11px;border:1px solid var(--line);border-radius:999px;padding:0 7px;background:var(--bg)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:12px;align-items:start}
.col{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.col h3{margin:0;padding:8px 12px;font-size:13px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;gap:8px}
.col h3 span{font-weight:400;color:var(--muted);font-size:12px}
.row{display:grid;grid-template-columns:22px 30px 1fr;gap:6px;padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer;align-items:start}
.row:last-child{border-bottom:0}
.rk{color:var(--muted);font-size:12px;padding-top:2px}
.rid{font-size:12px;font-weight:600;word-break:break-all}
.rsrc{font-size:11px;color:var(--muted)}
.rtext{display:none;grid-column:1 / -1;font-size:12.5px;margin-top:4px}
.row.open .rtext{display:block}
.hl{background:var(--hl) !important}
.flash{outline:2px solid var(--accent)}
.cited{font-size:10px;color:var(--accent);border:1px solid var(--accent);border-radius:4px;padding:0 4px;margin-left:5px}
#metrics{padding:18px 24px 60px;max-width:1000px}
#metrics ol{padding-left:20px} #metrics li{margin:6px 0}
.empty{color:var(--muted);padding:30px}
@media (max-width: 900px){
  #explorer{grid-template-columns:1fr;height:auto}
  aside{max-height:38vh;border-right:0;border-bottom:1px solid var(--line)}
  main{overflow:visible}
}
</style>
</head>
<body>
<header>
  <h1>FinSearch evaluation explorer</h1>
  <div class="tabs" role="tablist">
    <button class="tab" role="tab" id="tab-explorer" aria-selected="true">Questions</button>
    <button class="tab" role="tab" id="tab-metrics" aria-selected="false">Metrics</button>
  </div>
  <span class="hint" id="hint">&uarr; &darr; or j / k to move between questions</span>
</header>

<div id="explorer">
  <aside>
    <div class="chips" id="typeChips"></div>
    <input id="search" type="search" placeholder="Search questions" aria-label="Search questions">
    <div id="qlist"></div>
  </aside>
  <main id="main"></main>
</div>
<section id="metrics" hidden></section>

<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
"use strict";
const D = JSON.parse(document.getElementById('data').textContent);
const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const label = {}; D.methods.forEach(m => label[m.key] = m.label);
const TYPE_NAMES = {terminology:'Terminology', natural:'Natural', unanswerable:'Unanswerable'};
const fmt = (v, d) => v == null ? 'n/a' : Number(v).toFixed(d == null ? 3 : d);

let state = {type:'all', search:'', qid:null};

function band(r){ return r == null ? 'u' : r <= 1 ? 'b1' : r <= 3 ? 'b2' : r <= 6 ? 'b3' : 'b4'; }
function badge(r, why){
  const t = r == null ? 'Not rated: this passage was outside the 10 passages the LLM judge saw' :
    'LLM judge rank ' + r + ' of 10' + (why ? ': ' + why : '');
  return '<span class="badge ' + band(r) + '" title="' + esc(t) + '">' + (r == null ? '&ndash;' : r) + '</span>';
}
function keyOf(q, id){ const j = q.passage_of[id]; return j != null ? 'j' + j : 'x' + id; }
function whyFor(q, id){ const j = q.passage_of[id]; return j == null ? '' : (q.judged.find(p => p.ids.indexOf(id) >= 0) || {}).justification || ''; }

/* ---------- sidebar ---------- */
function visibleQuestions(){
  const s = state.search.trim().toLowerCase();
  return D.questions.filter(q => (state.type === 'all' || q.type === state.type) &&
    (!s || q.question.toLowerCase().indexOf(s) >= 0 || q.qid.indexOf(s) >= 0));
}
function renderChips(){
  const types = ['all'].concat(Object.keys(TYPE_NAMES));
  $('#typeChips').innerHTML = types.map(t => {
    const n = t === 'all' ? D.questions.length : D.questions.filter(q => q.type === t).length;
    return '<button class="chip" data-type="' + t + '" aria-pressed="' + (state.type === t) + '">' +
      (t === 'all' ? 'All' : TYPE_NAMES[t]) + ' (' + n + ')</button>';
  }).join('');
}
function renderList(){
  const qs = visibleQuestions();
  $('#qlist').innerHTML = qs.length ? qs.map(q =>
    '<button class="qitem" data-qid="' + q.qid + '"' + (q.qid === state.qid ? ' aria-current="true"' : '') + '>' +
    '<span class="qid">' + q.qid + '</span><span class="type">' + TYPE_NAMES[q.type] + '</span>' +
    '<span class="qtext">' + esc(q.question) + '</span></button>').join('') :
    '<div class="empty">No questions match.</div>';
}

/* ---------- question view ---------- */
function answerHtml(q){
  const r = q.rag;
  if (!r) return '<div class="card">No RAG result recorded for this question.</div>';
  const body = esc(r.answer).replace(/\[(\d+)\]/g, '<button class="cite" data-n="$1" title="Show passage $1 below">[$1]</button>');
  const tags = (r.declined ? '<span class="tag declined">Declined: &ldquo;couldn&rsquo;t find this in the filings&rdquo;</span>' :
                             '<span class="tag answered">Answered</span>') +
    (r.invalid_citations && r.invalid_citations.length ? '<span class="tag warn">invalid citations: ' + esc(r.invalid_citations.join(', ')) + '</span>' : '');
  const t = [r.retrieval_s != null ? 'retrieval ' + r.retrieval_s.toFixed(2) + ' s' : null,
             r.generation_s != null ? 'generation ' + r.generation_s.toFixed(1) + ' s' : null,
             'total ' + r.elapsed_s.toFixed(1) + ' s'].filter(Boolean).join(' &middot; ');
  const cited = r.cited.map(c => { const p = D.passages[c.id] || {};
    return '<div class="meta">[' + c.n + '] ' + esc(c.id) + ' &mdash; ' + esc(p.source || '') + ' &middot; ' +
      badge(q.rating_of[c.id], whyFor(q, c.id)).replace('class="badge','class="badge') + '</div>'; }).join('');
  return '<div class="card"><div>' + tags + '</div><div class="answer" style="margin-top:8px">' + body + '</div>' +
    cited + '<div class="meta">' + t + '</div></div>';
}
function metricsHtml(q){
  if (!q.metrics) return '<div class="card meta" style="margin-top:0">No relevance metrics for this question: the judge found no passage that answers it, so every passage is rated only by closeness. Latency is shown in the columns below.</div>';
  const keys = ['ndcg','mrr','recall'];
  const best = {}; keys.forEach(k => best[k] = Math.max.apply(null, D.methods.map(m => (q.metrics[m.key] || {})[k] || 0)));
  return '<table><tr><th>Method</th><th>nDCG@10</th><th>MRR</th><th>Recall@10</th><th>Latency</th></tr>' +
    D.methods.map(m => { const x = q.metrics[m.key] || {}, run = q.runs[m.key];
      return '<tr><td>' + label[m.key] + '</td>' + keys.map(k => '<td class="' + (x[k] != null && x[k] === best[k] && best[k] > 0 ? 'best' : '') + '">' + fmt(x[k]) + '</td>').join('') +
        '<td>' + (run ? run.elapsed_ms.toFixed(0) + ' ms' : 'n/a') + '</td></tr>'; }).join('') + '</table>';
}
function retrievedBy(q, key){
  const out = [];
  D.methods.forEach(m => { const run = q.runs[m.key]; if (!run) return;
    const hit = run.results.find(r => keyOf(q, r.id) === key); if (hit) out.push(label[m.key] + ' #' + hit.rank); });
  if (q.rag){ const hit = q.rag.results.find(r => keyOf(q, r.id) === key); if (hit) out.push('RAG passage [' + hit.rank + ']'); }
  return out;
}
function judgeHtml(q){
  return '<div class="judge">' + q.judged.map((p, i) => {
    const id = p.ids[0], d = D.passages[id] || {}, key = keyOf(q, id), by = retrievedBy(q, key);
    return '<div class="jcard" data-key="' + key + '">' + badge(p.rating, p.justification) +
      '<div><div class="jwhy">' + esc(p.justification) + '</div>' +
      '<div class="jsrc">' + esc(id) + (p.ids.length > 1 ? ' (+' + (p.ids.length - 1) + ' identical: ' + esc(p.ids.slice(1).join(', ')) + ')' : '') + ' &middot; ' + esc(d.source || '') + '</div>' +
      '<div class="jtext">' + esc(d.text || '') + '</div>' +
      '<div class="by">' + (by.length ? by.map(b => '<span>' + esc(b) + '</span>').join('') : '<span>not retrieved by any method in its top 10</span>') + '</div></div></div>';
  }).join('') + '</div>';
}
function colHtml(q, title, sub, results, rag){
  const citedN = rag && q.rag ? q.rag.cited.map(c => c.n) : [];
  return '<div class="col"><h3>' + title + '<span>' + sub + '</span></h3>' + results.map(r => {
    const d = D.passages[r.id] || {}, rating = q.rating_of[r.id];
    return '<div class="row" data-key="' + keyOf(q, r.id) + '"' + (rag ? ' data-n="' + r.rank + '"' : '') + '>' +
      '<span class="rk">' + r.rank + '</span>' + badge(rating, whyFor(q, r.id)) +
      '<div><div class="rid">' + esc(r.id) + (citedN.indexOf(r.rank) >= 0 ? '<span class="cited">cited</span>' : '') + '</div>' +
      '<div class="rsrc">' + esc(d.source || '') + (r.rerank_score != null ? ' &middot; rerank ' + r.rerank_score.toFixed(2) : (r.score != null ? ' &middot; score ' + Number(r.score).toFixed(4) : '')) + '</div></div>' +
      '<div class="rtext">' + esc(d.text || '') + '</div></div>';
  }).join('') + '</div>';
}
function renderQuestion(q){
  const cols = D.methods.map(m => { const run = q.runs[m.key];
    return run ? colHtml(q, label[m.key], run.elapsed_ms.toFixed(0) + ' ms', run.results, false) :
      '<div class="col"><h3>' + label[m.key] + '</h3><div class="empty">no result</div></div>'; }).join('') +
    (q.rag ? colHtml(q, 'RAG &mdash; passages sent to the LLM', 'top ' + q.rag.results.length, q.rag.results, true) : '');
  $('#main').innerHTML =
    '<div class="qhead">' + esc(q.question) + '</div><div class="meta" style="margin:0 0 4px">' + q.qid +
    '<span class="type">' + TYPE_NAMES[q.type] + '</span></div>' +
    '<h2>RAG answer</h2>' + answerHtml(q) +
    '<h2>Scores for this question<small>judge ratings used as ground truth</small></h2>' + metricsHtml(q) +
    '<h2>LLM judge ranking<small>the 10 pooled passages, best first &mdash; click a card to expand</small></h2>' +
    '<div class="legend">Rating: ' + badge(1) + ' directly addresses ' + badge(2) + badge(3) + ' closely related ' +
    badge(4) + badge(6) + ' background ' + badge(8) + badge(10) + ' limited / off-topic ' + badge(null) + ' not judged</div>' +
    judgeHtml(q) +
    '<h2>Search and RAG rankings<small>each passage shows the judge&rsquo;s rating; hover a passage to highlight it everywhere, click to read it</small></h2>' +
    '<div class="cols">' + cols + '</div>';
  $('#main').scrollTop = 0;
}
function select(qid, noHash){
  const q = D.questions.find(x => x.qid === qid); if (!q) return;
  state.qid = qid; renderList(); renderQuestion(q);
  if (!noHash) history.replaceState(null, '', '#' + qid);
  const it = document.querySelector('.qitem[data-qid="' + qid + '"]'); if (it && it.scrollIntoView) it.scrollIntoView({block:'nearest'});
}

/* ---------- metrics tab ---------- */
function renderMetrics(){
  const M = D.metrics, keys = ['ndcg','mrr','recall'];
  const best = {}; keys.forEach(k => best[k] = Math.max.apply(null, D.methods.map(m => M.summary[m.key][k] || 0)));
  const bestLat = Math.min.apply(null, D.methods.map(m => (M.latency[m.key] || {mean_ms:Infinity}).mean_ms));
  const main = '<table><tr><th>Method</th><th>nDCG@10</th><th>MRR</th><th>Recall@10</th><th>Avg latency (ms)</th><th>Median (ms)</th><th>Top-10 judged</th></tr>' +
    D.methods.map(m => { const s = M.summary[m.key], l = M.latency[m.key] || {};
      return '<tr><td>' + label[m.key] + '</td>' + keys.map(k => '<td class="' + (s[k] === best[k] ? 'best' : '') + '">' + fmt(s[k]) + '</td>').join('') +
        '<td class="' + (l.mean_ms === bestLat ? 'best' : '') + '">' + fmt(l.mean_ms, 1) + '</td><td>' + fmt(l.median_ms, 1) + '</td>' +
        '<td>' + Math.round(100 * (s.judged_share_of_top_k || 0)) + '%</td></tr>'; }).join('') + '</table>';
  const types = Object.keys(M.by_type).map(t => '<h2>' + TYPE_NAMES[t] + ' questions <small>n = ' +
    D.questions.filter(q => q.type === t).length + '</small></h2><table><tr><th>Method</th><th>nDCG@10</th><th>MRR</th><th>Recall@10</th></tr>' +
    D.methods.map(m => { const s = M.by_type[t][m.key]; return '<tr><td>' + label[m.key] + '</td><td>' + fmt(s.ndcg) + '</td><td>' + fmt(s.mrr) + '</td><td>' + fmt(s.recall) + '</td></tr>'; }).join('') + '</table>').join('');
  const rag = M.latency_rag ? '<p class="meta">RAG answer (retrieve + LLM), for reference: mean ' + (M.latency_rag.mean_ms / 1000).toFixed(1) + ' s per question.</p>' : '';
  $('#metrics').innerHTML = '<h2 style="margin-top:6px">Results over ' + M.n_questions + ' answerable questions</h2>' + main + rag + types +
    '<h2>Assumptions</h2><ol>' + M.assumptions.map(a => '<li>' + esc(a) + '</li>').join('') + '</ol>' +
    '<p class="meta">Built ' + esc(D.meta.built_at) + ' from ' + esc(D.meta.raw_file) + ' and ' + esc(D.meta.judged_file) + '.</p>';
}
function showTab(name){
  const ex = name === 'explorer';
  $('#explorer').hidden = !ex; $('#metrics').hidden = ex; $('#hint').style.visibility = ex ? 'visible' : 'hidden';
  $('#tab-explorer').setAttribute('aria-selected', ex); $('#tab-metrics').setAttribute('aria-selected', !ex);
}

/* ---------- events ---------- */
document.addEventListener('click', e => {
  const t = e.target;
  const chip = t.closest('.chip'); if (chip){ state.type = chip.dataset.type; renderChips(); renderList(); const v = visibleQuestions(); if (v.length && !v.some(q => q.qid === state.qid)) select(v[0].qid); return; }
  const qi = t.closest('.qitem'); if (qi){ select(qi.dataset.qid); return; }
  const cite = t.closest('.cite'); if (cite){ const row = document.querySelector('.row[data-n="' + cite.dataset.n + '"]');
    if (row){ row.classList.add('open','flash'); row.scrollIntoView({behavior:'smooth', block:'center'}); setTimeout(() => row.classList.remove('flash'), 1600); } return; }
  const row = t.closest('.row'); if (row){ row.classList.toggle('open'); return; }
  const jc = t.closest('.jcard'); if (jc){ jc.classList.toggle('open'); return; }
});
document.addEventListener('mouseover', e => {
  const el = e.target.closest && e.target.closest('[data-key]');
  document.querySelectorAll('.hl').forEach(n => n.classList.remove('hl'));
  if (el) document.querySelectorAll('[data-key="' + el.dataset.key + '"]').forEach(n => n.classList.add('hl'));
});
$('#search').addEventListener('input', e => { state.search = e.target.value; renderList(); });
$('#tab-explorer').onclick = () => showTab('explorer');
$('#tab-metrics').onclick = () => showTab('metrics');
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.metaKey || e.ctrlKey || e.altKey) return;
  const dir = (e.key === 'ArrowDown' || e.key === 'j') ? 1 : (e.key === 'ArrowUp' || e.key === 'k') ? -1 : 0;
  if (!dir || $('#explorer').hidden) return;
  const v = visibleQuestions(), i = v.findIndex(q => q.qid === state.qid), n = v[Math.min(v.length - 1, Math.max(0, i + dir))];
  if (n){ e.preventDefault(); select(n.qid); }
});
window.addEventListener('hashchange', () => { const id = location.hash.slice(1); if (id){ showTab('explorer'); select(id, true); } });

renderChips(); renderMetrics();
select((location.hash.slice(1) && D.questions.some(q => q.qid === location.hash.slice(1))) ? location.hash.slice(1) : D.questions[0].qid, true);
})();
</script>
</body>
</html>
"""


def run(args) -> int:
    data = build_data(args.judged, args.raw)
    html = render(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    log.info("Wrote %s (%.1f MB, %d questions, %d passages). Open it in a browser.",
             args.out, len(html.encode("utf-8")) / 1e6, len(data["questions"]), len(data["passages"]))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build the single-file HTML results explorer.")
    p.add_argument("--judged", type=Path, default=metrics.DEFAULT_JUDGED)
    p.add_argument("--raw", type=Path, default=DEFAULT_OUT)
    p.add_argument("--out", type=Path, default=DEFAULT_HTML)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
