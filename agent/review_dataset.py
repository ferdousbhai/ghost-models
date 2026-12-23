#!/usr/bin/env python3
"""Generate a self-contained offline HTML viewer for reviewing `agent/raw_shards/*.jsonl`.

Zero dependencies, zero servers: embeds all rows as JSON inside one static HTML file
(`agent/out/review_shards.html`, gitignored) with instant track filtering, full-text search,
tool filters, stratified random sampling, keyboard navigation (`j`/`k`/`f`/`/`), and
one-click export of flagged row IDs + notes.

Usage:
  python3 review_dataset.py
  python3 review_dataset.py --raw-dir raw_shards --out out/review_shards.html
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ghost-agent Dataset Reviewer (__TOTAL__ rows)</title>
<style>
  :root {
    --bg: #0f1115; --panel: #161922; --panel2: #1d212d; --border: #2a3040;
    --text: #e6eaf2; --muted: #93a0b8; --accent: #7aa2f7; --green: #73daca;
    --amber: #e0af68; --red: #f7768e; --purple: #bb9af7;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 14px/1.5 var(--sans); }
  header {
    position: sticky; top: 0; z-index: 10; background: rgba(15,17,21,.96);
    border-bottom: 1px solid var(--border); padding: 12px 16px; backdrop-filter: blur(8px);
  }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .row + .row { margin-top: 8px; }
  input[type=search], select {
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font: 13px var(--sans);
  }
  input[type=search] { flex: 1; min-width: 220px; }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 10px; font: 12px var(--sans); cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: var(--accent); color: #0b0d12; border-color: var(--accent); font-weight: 600; }
  button.warn { border-color: var(--red); color: var(--red); }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    padding: 3px 8px; border-radius: 999px; font-size: 12px; background: var(--panel);
    border: 1px solid var(--border); color: var(--muted); cursor: pointer;
  }
  .pill.active { background: var(--accent); color: #0b0d12; border-color: var(--accent); font-weight: 600; }
  .meta { color: var(--muted); font-size: 12px; margin-left: auto; }
  main { max-width: 1080px; margin: 16px auto; padding: 0 16px 48px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    margin-bottom: 14px; overflow: hidden;
  }
  .card.focused { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .card.flagged { border-color: var(--red); }
  .card-head {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    padding: 8px 12px; background: var(--panel2); border-bottom: 1px solid var(--border);
    font-size: 12px;
  }
  .id { font-family: var(--mono); color: var(--accent); font-weight: 600; }
  .badge {
    padding: 2px 6px; border-radius: 4px; font-family: var(--mono); font-size: 11px;
    background: #222738; color: var(--muted);
  }
  .badge.tool { color: var(--amber); }
  .badge.ask { color: var(--purple); }
  .badge.guard { color: var(--red); }
  .card-actions { margin-left: auto; display: flex; gap: 6px; align-items: center; }
  .note-input {
    width: 100%; background: #12151d; color: var(--text); border: 0; border-top: 1px solid var(--border);
    padding: 6px 12px; font: 12px var(--mono); display: none;
  }
  .card.flagged .note-input { display: block; }
  .msgs { padding: 10px 12px; display: flex; flex-direction: column; gap: 8px; }
  .msg { padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border); }
  .msg.user { background: #172033; border-color: #273756; }
  .msg.assistant { background: #141d1c; border-color: #233b37; }
  .msg.tool { background: #191721; border-color: #2f2a3f; }
  .role {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
    color: var(--muted); margin-bottom: 4px;
  }
  .msg.user .role { color: var(--accent); }
  .msg.assistant .role { color: var(--green); }
  .msg.tool .role { color: var(--purple); }
  pre, .text {
    margin: 0; white-space: pre-wrap; word-break: break-word; font-family: var(--sans);
  }
  pre.code {
    margin-top: 6px; padding: 8px; border-radius: 6px; background: #0c0e13;
    border: 1px solid #222736; font: 12px/1.45 var(--mono); color: #d5dce8; overflow-x: auto;
  }
  .tc-name { font-family: var(--mono); color: var(--amber); font-weight: 600; font-size: 12px; }
  .pager { display: flex; justify-content: center; gap: 8px; align-items: center; margin: 16px 0; }
  .keys { font-family: var(--mono); font-size: 11px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="row">
    <input id="q" type="search" placeholder="Search text, commands, IDs (press /)">
    <select id="toolFilter">
      <option value="all">All rows</option>
      <option value="any_tool">With tool calls</option>
      <option value="multi_tool">2+ tool calls</option>
      <option value="multi_turn">2+ user turns</option>
      <option value="no_tool">No tool calls</option>
      <option value="bash">Calls bash</option>
      <option value="edit_file">Calls edit_file</option>
      <option value="ask_question">Calls ask_question</option>
      <option value="tool_guard">Mentions [tool_guard:]</option>
      <option value="flagged">Flagged only</option>
    </select>
    <button id="btnSample">Random 20</button>
    <button id="btnReset">Reset</button>
    <button id="btnExport">Export Flagged (0)</button>
    <span class="meta" id="stats"></span>
  </div>
  <div class="row">
    <div class="pills" id="tracks"></div>
  </div>
  <div class="row keys">Keys: j / k next-prev · f flag focused · / search · n / p next-prev page</div>
</header>
<main>
  <div class="pager" id="pagerTop"></div>
  <div id="list"></div>
  <div class="pager" id="pagerBot"></div>
</main>
<script id="dataset" type="application/json">__DATA_JSON__</script>
<script>
const ROWS = JSON.parse(document.getElementById('dataset').textContent);
const PAGE_SIZE = 40;
const STORE_KEY = 'ghost_agent_review_flags_v1';
let flags = {};
try { flags = JSON.parse(localStorage.getItem(STORE_KEY) || '{}'); } catch {}
let state = { track: 'all', q: '', tool: 'all', page: 0, sampleIds: null, focus: 0 };

const trackCounts = {};
for (const r of ROWS) {
  const t = r.track || 'unknown';
  trackCounts[t] = (trackCounts[t] || 0) + 1;
}

function saveFlags() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(flags)); } catch {}
  const n = Object.keys(flags).length;
  const btn = document.getElementById('btnExport');
  btn.textContent = `Export Flagged (${n})`;
  btn.disabled = n === 0;
}

function rowTools(r) {
  const out = new Set();
  for (const m of r.messages || []) {
    for (const tc of m.tool_calls || []) {
      const name = tc && tc.function && tc.function.name;
      if (name) out.add(name);
    }
  }
  return out;
}

function rowBlob(r) {
  if (r._blob === undefined) r._blob = JSON.stringify(r).toLowerCase();
  return r._blob;
}

function rowToolCount(r) {
  let n = 0;
  for (const m of r.messages || []) n += (m.tool_calls || []).length;
  return n;
}

function rowUserTurns(r) {
  let n = 0;
  for (const m of r.messages || []) if (m.role === 'user') n++;
  return n;
}

function filteredRows() {
  const q = state.q.trim().toLowerCase();
  return ROWS.filter(r => {
    if (state.sampleIds && !state.sampleIds.has(r.id)) return false;
    if (state.track !== 'all' && (r.track || 'unknown') !== state.track) return false;
    const tools = rowTools(r);
    if (state.tool === 'any_tool' && tools.size === 0) return false;
    if (state.tool === 'multi_tool' && rowToolCount(r) < 2) return false;
    if (state.tool === 'multi_turn' && rowUserTurns(r) < 2) return false;
    if (state.tool === 'no_tool' && tools.size > 0) return false;
    if ((state.tool === 'bash' || state.tool === 'edit_file' || state.tool === 'ask_question') && !tools.has(state.tool)) return false;
    if (state.tool === 'tool_guard' && !rowBlob(r).includes('[tool_guard:')) return false;
    if (state.tool === 'flagged' && !flags[r.id]) return false;
    if (q && !rowBlob(r).includes(q)) return false;
    return true;
  });
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderTracks() {
  const el = document.getElementById('tracks');
  const names = ['all', ...Object.keys(trackCounts).sort()];
  el.innerHTML = names.map(t => {
    const n = t === 'all' ? ROWS.length : trackCounts[t];
    const cls = state.track === t ? 'pill active' : 'pill';
    return `<span class="${cls}" data-track="${esc(t)}">${esc(t)} (${n})</span>`;
  }).join('');
  el.querySelectorAll('.pill').forEach(p => p.onclick = () => {
    state.track = p.dataset.track; state.page = 0; state.focus = 0; state.sampleIds = null; render();
  });
}

function renderToolCall(tc) {
  const fn = tc.function || {};
  const args = fn.arguments || {};
  if (fn.name === 'bash') {
    const desc = args.description ? `# ${args.description}\n` : '';
    return `<div><span class="tc-name">bash</span><pre class="code">${esc(desc + (args.command || ''))}</pre></div>`;
  }
  if (fn.name === 'edit_file') {
    const body = `path: ${args.path || ''}\n--- old\n${args.old_text || ''}\n+++ new\n${args.new_text || ''}`;
    return `<div><span class="tc-name">edit_file</span><pre class="code">${esc(body)}</pre></div>`;
  }
  if (fn.name === 'ask_question') {
    const opts = (args.options || []).map((o, i) => `  ${i + 1}. ${o}`).join('\n');
    return `<div><span class="tc-name">ask_question</span><pre class="code">${esc((args.question || '') + '\n' + opts)}</pre></div>`;
  }
  return `<div><span class="tc-name">${esc(fn.name)}</span><pre class="code">${esc(JSON.stringify(args, null, 2))}</pre></div>`;
}

function renderCard(r, idx) {
  const tools = [...rowTools(r)];
  const isFlagged = Boolean(flags[r.id]);
  const hasGuard = rowBlob(r).includes('[tool_guard:');
  const badges = [
    `<span class="badge">${esc(r.track || 'unknown')}</span>`,
    `<span class="badge">${esc(r._file)}</span>`,
    ...tools.map(t => `<span class="badge ${t === 'ask_question' ? 'ask' : 'tool'}">${esc(t)}</span>`),
    ...(hasGuard ? ['<span class="badge guard">tool_guard</span>'] : []),
  ].join('');
  const msgs = (r.messages || []).map(m => {
    const role = m.role || 'unknown';
    const parts = [];
    if (m.content) {
      parts.push(role === 'tool' ? `<pre class="code">${esc(m.content)}</pre>` : `<div class="text">${esc(m.content)}</div>`);
    }
    for (const tc of m.tool_calls || []) parts.push(renderToolCall(tc));
    return `<div class="msg ${esc(role)}"><div class="role">${esc(role)}</div>${parts.join('')}</div>`;
  }).join('');
  const note = isFlagged ? (flags[r.id].note || '') : '';
  return `<article class="card ${isFlagged ? 'flagged' : ''} ${idx === state.focus ? 'focused' : ''}" data-idx="${idx}" data-id="${esc(r.id)}">
    <div class="card-head">
      <span class="id">${esc(r.id)}</span>
      ${badges}
      <div class="card-actions">
        <button class="flag-btn ${isFlagged ? 'warn' : ''}" data-id="${esc(r.id)}">${isFlagged ? 'Flagged' : 'Flag (f)'}</button>
      </div>
    </div>
    <div class="msgs">${msgs}</div>
    <input class="note-input" data-id="${esc(r.id)}" placeholder="Optional review note for ${esc(r.id)}..." value="${esc(note)}">
  </article>`;
}

function renderPager(el, total, pages) {
  el.innerHTML = `<button id="${el.id}_prev" ${state.page <= 0 ? 'disabled' : ''}>Prev</button>
    <span class="keys">Page ${pages ? state.page + 1 : 0} / ${pages} (${total} matching)</span>
    <button id="${el.id}_next" ${state.page + 1 >= pages ? 'disabled' : ''}>Next</button>`;
  document.getElementById(`${el.id}_prev`).onclick = () => { if (state.page > 0) { state.page--; state.focus = 0; render(); window.scrollTo(0, 0); } };
  document.getElementById(`${el.id}_next`).onclick = () => { if (state.page + 1 < pages) { state.page++; state.focus = 0; render(); window.scrollTo(0, 0); } };
}

function toggleFlag(id) {
  if (flags[id]) delete flags[id];
  else flags[id] = { id, track: (ROWS.find(x => x.id === id) || {}).track || '', note: '' };
  saveFlags();
  render();
}

function render() {
  renderTracks();
  const rows = filteredRows();
  const pages = Math.ceil(rows.length / PAGE_SIZE);
  if (state.page >= pages) state.page = Math.max(0, pages - 1);
  const slice = rows.slice(state.page * PAGE_SIZE, (state.page + 1) * PAGE_SIZE);
  if (state.focus >= slice.length) state.focus = Math.max(0, slice.length - 1);
  const withTools = rows.filter(r => rowToolCount(r) > 0).length;
  document.getElementById('stats').textContent = `${rows.length} / ${ROWS.length} rows (${withTools} with tools)` + (state.sampleIds ? ' (random sample)' : '');
  renderPager(document.getElementById('pagerTop'), rows.length, pages);
  renderPager(document.getElementById('pagerBot'), rows.length, pages);
  const list = document.getElementById('list');
  list.innerHTML = slice.map((r, i) => renderCard(r, i)).join('');
  list.querySelectorAll('.flag-btn').forEach(b => b.onclick = () => toggleFlag(b.dataset.id));
  list.querySelectorAll('.note-input').forEach(inp => inp.oninput = () => {
    if (flags[inp.dataset.id]) { flags[inp.dataset.id].note = inp.value; saveFlags(); }
  });
}

document.getElementById('q').oninput = e => { state.q = e.target.value; state.page = 0; state.focus = 0; render(); };
document.getElementById('toolFilter').onchange = e => { state.tool = e.target.value; state.page = 0; state.focus = 0; render(); };
document.getElementById('btnSample').onclick = () => {
  state.sampleIds = null;
  const pool = filteredRows();
  const copy = [...pool];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  state.sampleIds = new Set(copy.slice(0, 20).map(r => r.id));
  state.page = 0; state.focus = 0; render();
};
document.getElementById('btnReset').onclick = () => {
  state = { track: 'all', q: '', tool: 'all', page: 0, sampleIds: null, focus: 0 };
  document.getElementById('q').value = '';
  document.getElementById('toolFilter').value = 'all';
  render();
};
document.getElementById('btnExport').onclick = () => {
  const items = Object.values(flags);
  if (!items.length) return;
  const out = items.map(x => JSON.stringify(x)).join('\n') + '\n';
  const blob = new Blob([out], { type: 'application/x-ndjson' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'flagged_dataset_rows.jsonl';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function moveFocus(delta) {
  const cards = [...document.querySelectorAll('.card')];
  if (!cards.length) return;
  cards[state.focus]?.classList.remove('focused');
  state.focus = Math.max(0, Math.min(cards.length - 1, state.focus + delta));
  cards[state.focus].classList.add('focused');
  cards[state.focus].scrollIntoView({ behavior: 'smooth', block: 'center' });
}
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') {
    if (e.key === 'Escape') e.target.blur();
    return;
  }
  const cards = [...document.querySelectorAll('.card')];
  if (e.key === '/') { e.preventDefault(); document.getElementById('q').focus(); }
  else if (e.key === 'j') moveFocus(1);
  else if (e.key === 'k') moveFocus(-1);
  else if (e.key === 'f' && cards[state.focus]) {
    toggleFlag(cards[state.focus].dataset.id);
  } else if (e.key === 'n') {
    document.getElementById('pagerTop_next')?.click();
  } else if (e.key === 'p') {
    document.getElementById('pagerTop_prev')?.click();
  }
});

saveFlags();
render();
</script>
</body>
</html>
"""


def load_rows(raw_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        for ln in path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            obj["_file"] = path.name
            rows.append(obj)
    # Show tool-using tracks first so Page 1 isn't dominated by alphabetical no-tool chat shards.
    rows.sort(
        key=lambda r: (
            0 if any(m.get("tool_calls") for m in r.get("messages", [])) else 1,
            str(r.get("track") or ""),
            str(r.get("id") or ""),
        )
    )
    return rows


def build_html(raw_dir: Path, out_path: Path) -> dict[str, Any]:
    rows = load_rows(raw_dir)
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    html = HTML_TEMPLATE.replace("__TOTAL__", str(len(rows))).replace("__DATA_JSON__", payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    counts = Counter(str(r.get("track") or "unknown") for r in rows)
    return {"total": len(rows), "tracks": len(counts), "out": str(out_path), "bytes": out_path.stat().st_size}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a static offline HTML reviewer for agent raw_shards/*.jsonl")
    ap.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "raw_shards")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out" / "review_shards.html")
    args = ap.parse_args(argv)
    info = build_html(args.raw_dir, args.out)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
