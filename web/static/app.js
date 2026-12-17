/* neural circuits — live: define -> train from random weights -> inspect discovery */
let cur = null, outIdx = 0, sig = {};
let fn = null;          // the function being learned: {names, onames, bits[], name, desc}
let wordBits = 3;

const $ = id => document.getElementById(id);
const activeObj = () => (cur.n_outputs > 1 && cur.outputs) ? cur.outputs[outIdx] : cur.outputs[0];
const MAX_INPUTS = 16;  // the server's limit (2^16 truth-table rows)

document.addEventListener('DOMContentLoaded', () => {
  bindControls();
  initModeNav();
  initSatSolver();
  if (location.hash === '#adder128') document.querySelector('[data-width="128"]').click();
  else if (defineFromExpr()) train();
});

/* ── function builder: an expression over input words → truth table ─── */
const FX_FUNCS = {
  maj: (...v) => +(v.filter(Boolean).length * 2 > v.length),
  popcount: v => { let c = 0; v = Math.max(0, Math.floor(v)); while (v) { c += v & 1; v >>= 1; } return c; },
  max: Math.max, min: Math.min, abs: Math.abs,
};

function parseExpr(expr) {
  const src = expr.trim();
  if (!src) throw new Error('write an expression, e.g. a + b');
  if (!/^[a-z0-9\s+\-*/%&|^~!<>=?:(),]*$/i.test(src)) throw new Error('only words a–z, numbers and + − * / % & | ^ ~ ! < > = ?: ( ) are allowed');
  const words = src.match(/[a-z_][a-z0-9_]*/gi) || [];
  const vars = [...new Set(words.filter(w => !(w in FX_FUNCS)))];
  const bad = vars.find(v => !/^[a-z]$/.test(v));
  if (bad) throw new Error(`unknown name "${bad}" — inputs are single letters; functions: ${Object.keys(FX_FUNCS).join(', ')}`);
  if (!vars.length) throw new Error('use at least one input word (a single letter)');
  vars.sort();
  let f;
  try { f = new Function(...vars, ...Object.keys(FX_FUNCS), `"use strict"; return (${src});`); }
  catch { throw new Error('the expression does not parse'); }
  return { vars, f };
}

/* inputs: each word is W bits, a0 = least significant; rows in the server's order
   (first input = most significant bit of the row index) */
function tableFromExpr(expr, W) {
  const { vars, f } = parseExpr(expr);
  const nIn = vars.length * W;
  if (nIn > MAX_INPUTS) throw new Error(`This expression supports up to ${Math.floor(MAX_INPUTS / vars.length)} bits per word. For wide addition use a + b (up to 128 bits).`);
  const names = W === 1 ? vars.slice() : vars.flatMap(v => [...Array(W).keys()].map(k => v + k));
  const rows = 1 << nIn, vals = new Array(rows), fv = Object.values(FX_FUNCS);
  for (let r = 0; r < rows; r++) {
    const words = vars.map((_, w) => {
      let x = 0;
      for (let k = 0; k < W; k++) x |= ((r >> (nIn - 1 - (w * W + k))) & 1) << k;
      return x;
    });
    let v = f(...words, ...fv);
    v = typeof v === 'boolean' ? +v : Math.floor(Number(v));
    if (!Number.isFinite(v)) v = 0;
    vals[r] = v;
  }
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const bitsOf = v => v <= 0 ? 1 : Math.floor(Math.log2(v)) + 1;
  // negative results: two's complement, one bit wider than the magnitude
  const nOut = Math.min(12, lo < 0 ? Math.max(bitsOf(hi), bitsOf(-lo - 1)) + 1 : bitsOf(hi));
  const onames = nOut === 1 ? ['f'] : [...Array(nOut).keys()].map(k => 'f' + k);
  const bits = onames.map((_, k) => vals.map(v => ((v >> k) & 1) ? '1' : '0').join(''));
  if (bits.every(b => !b.includes('1')) || bits.every(b => !b.includes('0')))
    throw new Error('this expression is constant on every input — nothing to learn');
  return {
    names, onames, bits, nIn, nOut, vars,
    name: `f(${vars.join(', ')}) = ${expr.trim()}`,
    desc: `${W}-bit word${vars.length > 1 ? 's' : ''} ${vars.join(', ')} · ${nIn} inputs · ${nOut} output bit${nOut > 1 ? 's' : ''} (f0 = least significant)`,
  };
}

function defineFromExpr() {
  if (wideStudio.configure()) return true;
  const box = document.querySelector('.fx-hint'), msg = $('fb-msg'), inp = $('fb-expr');
  try {
    fn = tableFromExpr(inp.value, wordBits);
    inp.classList.remove('bad'); box.classList.remove('err');
    $('fb-head').textContent = `f(${fn.vars.join(', ')}) =`;
    $('fb-shape').textContent = `${fn.nIn} in → ${fn.nOut} out`;
    msg.textContent = `${2 ** fn.nIn} rows · the learner sees ${$('s-examples').value}% of them` +
      (/\^\s*\d/.test(inp.value) ? '  ·  note: ^ is xor here — for a square write a*a' : '');
    $('def-info').innerHTML = `<b>${esc(fn.name)}</b>${esc(fn.desc)}`;
    return true;
  } catch (e) {
    inp.classList.add('bad'); box.classList.add('err');
    $('fb-shape').textContent = 'Check equation';
    msg.textContent = e.message;
    return false;
  }
}

function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

/* ── controls ───────────────────────────────────────────────────────── */
function bindControls() {
  $('s-examples').addEventListener('input', e => {
    $('v-examples').textContent = e.target.value + '%';
    if (fn && !fn.edited) defineFromExpr();
  });
  const inp = $('fb-expr');
  let t = null;
  inp.addEventListener('input', () => { clearTimeout(t); t = setTimeout(defineFromExpr, 150); });
  function applyExpr() {
    clearTimeout(t);
    if (defineFromExpr()) train();
  }
  inp.addEventListener('keydown', e => { if (e.key === 'Enter') applyExpr(); });
  const setW = w => {
    wordBits = Math.max(1, Math.min(128, Math.trunc(w) || 1));
    $('fb-w').value = wordBits;
    applyExpr();
  };
  $('fb-w').onchange = e => setW(+e.target.value);
  $('fb-w').onkeydown = e => { if (e.key === 'Enter') e.target.blur(); };
  document.querySelectorAll('[data-width]').forEach(el => el.onclick = () => {
    inp.value = 'a + b';
    setW(+el.dataset.width);
  });
  $('fb-wm').onclick = () => setW(wordBits - 1);
  $('fb-wp').onclick = () => setW(wordBits + 1);
  document.querySelectorAll('.fx-try i').forEach(el => el.onclick = () => {
    inp.value = el.textContent;
    setW(Math.min(wordBits, Math.floor(MAX_INPUTS / parseExpr(inp.value).vars.length)));
  });
  $('btn-train').onclick = () => { if (fn && fn.edited) train(); else if (defineFromExpr()) train(); };
  $('btn-rand').onclick = () => setEach(() => Math.random() > .5 ? 1 : 0);
  $('btn-zero').onclick = () => setEach(() => 0);
  $('btn-flip').onclick = () => setEach(n => sig[n] ? 0 : 1);
  window.addEventListener('resize', () => {
    if (cur) { draw(); drawCurve(); }
    if (currentMode === 'sat') { satDrawCanvas(); satDrawCurve(); }
  });
  window.addEventListener('keydown', e => { if (e.key === 'Escape') document.activeElement?.blur?.(); });
}

let es = null; // live training stream

function streamURL() {
  const q = new URLSearchParams();
  q.set('examples', $('s-examples').value);
  q.set('queries', $('s-queries').checked ? '1' : '0');
  const s = $('s-seed').value.trim();
  if (s !== '') {
    if (!/^-?\d+$/.test(s)) throw new Error('seed must be an integer');
    q.set('seed', s);
  }
  if (!fn) throw new Error('define a function first');
  q.set('n', fn.nIn);
  fn.bits.forEach(b => q.append('bits', b));
  q.set('names', fn.names.join(','));
  q.set('onames', fn.onames.join(','));
  q.set('name', fn.name);
  q.set('desc', fn.desc);
  return '/api/train_stream?' + q.toString();
}

async function train() {
  if (fn && fn.isWide) return wideStudio.run();
  if (es) { es.close(); es = null; }
  stopPlayer();
  const btn = $('btn-train'), st = $('status');
  if (!fn) { st.className = 'status err'; st.textContent = 'define a function first'; return; }

  const s = $('s-seed').value.trim();
  if (s !== '' && !/^-?\d+$/.test(s)) { st.className = 'status err'; st.textContent = 'seed must be an integer'; return; }

  btn.disabled = true;
  st.className = 'status training';
  st.textContent = 'connecting…';
  $('cdesc').textContent = 'peeling…';

  let url;
  try {
    if (fn.nIn > 10) {
      const payload = {
        custom: {
          n_inputs: fn.nIn, bitstrings: fn.bits,
          input_names: fn.names, output_names: fn.onames,
          name: fn.name, description: fn.desc,
        },
        examples: +$('s-examples').value,
        queries: $('s-queries').checked,
        seed: s === '' ? null : +s,
      };
      const res = await fetch('/api/prepare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'failed to prepare job');
      url = '/api/train_stream?job=' + encodeURIComponent(data.job);
    } else {
      url = streamURL();
    }
  } catch (e) {
    st.className = 'status err'; st.textContent = e.message; btn.disabled = false; return;
  }

  es = new EventSource(url);
  es.onmessage = onStream;
  es.onerror = () => {
    st.className = 'status err';
    st.textContent = 'stream error — check the server';
    if (es) { es.close(); es = null; }
    btn.disabled = false;
  };
}

/* ── live peeling: frames are replayed at a readable pace ─────────────── */
let frames = [], player = null, pendingDone = null, flick = null;

function stopPlayer() {
  frames = []; pendingDone = null;
  if (player) { clearTimeout(player); player = null; }
  if (flick) { clearTimeout(flick); flick = null; }
}

function frameDelay() {
  // a short run plays slowly enough to follow; a long one speeds up
  return Math.max(170, Math.min(650, 7000 / Math.max(frames.length + 4, 1)));
}

function pump() {
  player = null;
  if (frames.length) {
    const f = frames.shift();
    showFrame(f);
    player = setTimeout(pump, f.phase === 'try' ? frameDelay() * 1.6 : frameDelay());
  } else if (pendingDone) {
    const d = pendingDone; pendingDone = null;
    finish(d);
  }
}

function showFrame(f) {
  if (!cur) return;
  const prevSolved = cur._live ? cur._live.solvedSet : new Set();
  cur.deep = { nodes: f.nodes, outputs: f.outputs, live: true };
  cur._byId = null;
  const solvedSet = new Set(f.outputs.map((o, j) => o === null ? -1 : j).filter(j => j >= 0));
  cur._live = { phase: f.phase, out: f.out, tries: f.tries, solvedSet, t0: performance.now() };
  if (f.out !== null && f.out !== undefined && cur.n_outputs > 1 && outIdx !== f.out) {
    outIdx = f.out; updateOutTabsHighlight();
  }
  // live progress curve: one point per frame
  const h = cur._hist;
  h.solved.push(Math.round(100 * f.solved / cur.n_outputs));
  h.examples.push(f.rows);
  h.round.push(h.round.length);
  const on = cur.output_names[outIdx];
  const st = $('status');
  st.className = 'status training';
  if (f.phase === 'try') {
    const k = f.tries.filter(x => 'node' in x).length;
    st.textContent = `fitting ${on} · searching one neuron over ${f.tries.length} signals` +
      (k ? ` (${k} hidden)` : '') + ` · ${f.rows} rows${f.queries ? ` (${f.queries} queried)` : ''}`;
    $('f-net').textContent = `${on} = neuron( ? ) — trying ${f.tries.length} candidate signals`;
  } else if (f.phase === 'solved') {
    const nd = nodeById(f.outputs[f.out]);
    st.textContent = `${cur.output_names[f.out]} locked in · ${f.solved}/${cur.n_outputs} outputs · pool ${f.pool} signals`;
    if (f.out === outIdx && nd) $('f-net').textContent = `${nd.name} = ${nd.def}`;
  } else {
    st.textContent = `peeling · ${f.solved}/${cur.n_outputs} outputs · pool ${f.pool} signals · ${f.rows} rows`;
  }
  $('f-sparse').textContent = `${f.solved}/${cur.n_outputs} outputs solved · ${f.nodes.length} signals in the circuit so far`;
  void prevSolved;
  evalAll(); drawCurve(); draw();
  if (f.phase === 'try') startFlicker();
}

function startFlicker() {
  if (flick) return;
  const loop = () => {
    flick = null;
    if (!(cur && cur._live && cur._live.phase === 'try')) return;
    draw();
    flick = setTimeout(loop, 70);
  };
  loop();
}

function finish(result) {
  if (flick) { clearTimeout(flick); flick = null; }
  const btn = $('btn-train'), st = $('status');
  const keep = outIdx, hist = cur && cur._hist;
  cur = result;
  cur._hist = hist;   // the curve keeps the steps watched live
  outIdx = Math.min(keep, cur.n_outputs - 1);
  render();
  const d = cur.deep;
  const seen = `${d.rows_given}/${d.rows_total} rows` + (d.membership ? ` + ${d.queries} queries` : '');
  st.className = d.proven ? 'status ok' : 'status err';
  st.innerHTML = d.proven
    ? `<b>proven exact</b> · ${cur.verify_mode} ✓ · learned from ${seen} · ${d.hidden} hidden signals · depth ${d.depth} · ${cur.train_ms} ms`
    : `<b>${d.proven_outputs}/${cur.n_outputs} outputs proven</b> · ${cur.accuracy}% of rows right · learned from ${seen} — try more examples`;
  $('foot-info').textContent =
    `${cur.name} · ${cur.examples}% of rows${d.membership ? ' + queries' : ''} · seed ${cur.seed}`;
  btn.disabled = false;
}

const GATE_CAP = 12;   // canvas column can show this many product gates legibly

function hiddenNote() {
  const o = activeObj();
  const n = o.monomials.filter(m => Math.abs(m.weight) >= 0.05).length;
  return n > GATE_CAP ? ` · showing top ${GATE_CAP} of ${n}` : '';
}

function onStream(ev) {
  const m = JSON.parse(ev.data);
  const btn = $('btn-train'), st = $('status');

  if (m.t === 'start') {
    cur = m; outIdx = 0;
    cur._hist = { round: [], solved: [], examples: [] };
    sig = {}; cur.input_names.forEach(n => sig[n] = 0);
    $('cname').textContent = cur.name;
    $('cdesc').textContent = cur.description;
    $('foot-info').textContent = `${cur.name} · ${cur.examples}% of rows · seed ${cur.seed}`;
    buildOutTabs(); buildInputs(); buildOuts(); buildTT();
    $('cmp').innerHTML = '<tr><td>learning…</td><td></td></tr>';
    $('f-poly').textContent = 'peeling…';
    $('f-ring').textContent = '…';
    $('f-net').textContent = '…';
    $('f-sparse').textContent = '…';
    st.className = 'status training';
    st.textContent = `seed ${cur.seed} · learning from ${cur.examples}% of the rows` +
      (cur.queries ? ' + membership queries' : '') + '…';
    evalAll(); drawCurve(); draw();
  } else if (m.t === 'frame') {
    frames.push(m);
    if (!player) pump();
  } else if (m.t === 'done') {
    if (es) { es.close(); es = null; }
    pendingDone = m.result;
    if (!player) pump();
  } else if (m.t === 'error') {
    stopPlayer();
    st.className = 'status err';
    st.textContent = m.message;
    $('cdesc').textContent = 'training note: ' + m.message;
    if (es) { es.close(); es = null; }
    btn.disabled = false;
  }
}

function updateOutTabsHighlight() {
  const tabs = $('out-tabs');
  if (!tabs) return;
  Array.from(tabs.children).forEach((b, i) => {
    b.className = i === outIdx ? 'on' : '';
  });
}

function buildOutTabs() {
  const tabs = $('out-tabs'); tabs.innerHTML = '';
  if (cur.n_outputs > 1) cur.outputs.forEach((o, i) => {
    const b = document.createElement('button');
    b.textContent = o.name; b.className = i === outIdx ? 'on' : '';
    b.onclick = () => { outIdx = i; render(); };
    tabs.appendChild(b);
    if (i === outIdx) requestAnimationFrame(() => b.scrollIntoView({ block: 'nearest', inline: 'nearest' }));
  });
}

/* ── render ─────────────────────────────────────────────────────────── */
function render() {
  $('cname').textContent = cur.name;
  $('cdesc').textContent = cur.description;

  buildOutTabs();

  buildInputs(); buildOuts(); updateFormula(); buildTT(); buildCmp();
  evalAll(); drawCurve(); draw();
}

function buildInputs() {
  const el = $('inputs'); el.innerHTML = '';
  cur.input_names.forEach(n => {
    const d = document.createElement('div');
    d.className = 'inp'; d.id = 'inp-' + n;
    d.innerHTML = `<b>${n}</b><span>0</span>`;
    d.onclick = () => { sig[n] = sig[n] ? 0 : 1; evalAll(); draw(); };
    el.appendChild(d);
  });
}

function buildOuts() {
  const el = $('outs'); el.innerHTML = '';
  if (cur.n_outputs > 1) cur.outputs.forEach(o => {
    el.innerHTML += `<div class="out" id="out-${o.name}"><b>${o.name}</b><i>0</i></div>`;
  });
  else el.innerHTML = `<div class="out" id="out-single"><b>${cur.output_names[0]}</b><i>0</i></div>`;
}

function buildCmp() {
  const b = cur.baselines;
  const rowsLbl = cur.n_inputs > 16 ? `2^${cur.n_inputs}` : (2 ** cur.n_inputs);
  if (cur.isWide) {
    $('cmp').innerHTML = `
      <tr><td>z3 formal proof</td><td>${esc(cur.verify_mode)}</td></tr>
      <tr><td>examples seen</td><td>${cur.deep.rows_given}</td></tr>
      <tr class="hi"><td>sparse_count (ours)</td><td>${b.circuit}%</td></tr>
      <tr><td class="dim" colspan="2">checked over all ${rowsLbl} rows</td></tr>`;
    return;
  }
  $('cmp').innerHTML = `
    <tr><td>linear perceptron (same rows)</td><td>${b.perceptron}%</td></tr>
    <tr><td>mlp 2-layer (same rows)</td><td>${b.mlp}%</td></tr>
    <tr class="hi"><td>deep peeling (ours)</td><td>${b.circuit}%</td></tr>
    <tr><td class="dim" colspan="2">% of all ${rowsLbl} rows right</td></tr>`;
}

function updateFormula() {
  const o = activeObj();
  $('f-poly').textContent = o.symbolic_expr;
  $('f-ring').textContent = o.boolean_ring;
  if (cur.deep) {
    updateDeepPanels();
    $('f-net').textContent = o.definition || 'unsolved — give the learner more examples';
    const nodes = deepClosure();
    const rowsLbl = cur.n_inputs > 16 ? `2^${cur.n_inputs}` : (2 ** cur.n_inputs);
    $('f-sparse').textContent = o.verified
      ? `exact on all ${rowsLbl} rows · ${nodes.length - 1} hidden signal${nodes.length === 2 ? '' : 's'} feed this output · polynomial has ${o.n_terms} terms`
      : `not exact: ${o.accuracy}% of rows right`;
    return;
  }
  const kept = o.monomials.filter(m => m.active).length;
  $('f-sparse').textContent = `${kept} / ${o.monomials.length} monomials active${hiddenNote()}`;
}

function buildTT() {
  const el = $('tt');
  if (cur.isWide) {
    const rows = cur.sample_rows || [], [va, vb] = cur.vars || ['a', 'b'], W = cur.W;
    if (!rows.length) { el.innerHTML = ''; return; }
    let h = `<table><thead><tr><th>${va} (hex)</th><th>${vb} (hex)</th><th>${va}+${vb}</th><th>${cur.output_names[outIdx]}</th></tr></thead><tbody>`;
    rows.forEach((r, i) => {
      const bit = Number((BigInt(r.s) >> BigInt(outIdx)) & 1n);
      h += `<tr id="wrow-${i}" class="given"><td>${esc(r.a)}</td><td>${esc(r.b)}</td><td>${esc(r.s)}</td><td class="ob">${bit}</td></tr>`;
    });
    el.classList.add('partial');
    el.innerHTML = h + '</tbody></table>';
    el.querySelectorAll('tr[id]').forEach(tr => tr.onclick = () => {
      const r = rows[+tr.id.split('-')[1]], av = BigInt(r.a), bv = BigInt(r.b);
      for (let k = 0; k < W; k++) {
        sig[va + k] = Number((av >> BigInt(k)) & 1n);
        sig[vb + k] = Number((bv >> BigInt(k)) & 1n);
      }
      evalAll(); draw();
    });
    return;
  }
  const outs = cur.output_names;
  let h = `<table><thead><tr>${cur.input_names.map(n => `<th>${n}</th>`).join('')}${outs.map(n => `<th>${n}</th>`).join('')}</tr></thead><tbody>`;
  const given = new Set((cur.train_rows || []).map(r => r.join('')));
  el.classList.toggle('partial', !!cur.train_rows && cur.train_rows.length < cur.truth_table.length);
  const flipped = (fn && fn.flipped) || new Set();
  const shownRows = cur.truth_table.length > 512 ? cur.truth_table.slice(0, 512) : cur.truth_table;
  shownRows.forEach((r, i) => {
    const key = cur.input_names.map(n => r.inputs[n] ?? 0).join('');
    h += `<tr id="row-${i}"${given.has(key) ? ' class="given"' : ''}>` + cur.input_names.map(n => `<td>${r.inputs[n] ?? 0}</td>`).join('');
    const vals = cur.n_outputs > 1 ? outs.map(n => r.outputs[n]) : [r.output];
    h += vals.map((v, j) => `<td class="ob${flipped.has(i + ':' + j) ? ' flipped' : ''}" data-j="${j}">${v}</td>`).join('');
    h += '</tr>';
  });
  el.innerHTML = h + '</tbody></table>';
  el.querySelectorAll('tr[id]').forEach(tr => tr.onclick = () => {
    const i = +tr.id.split('-')[1], r = cur.truth_table[i];
    cur.input_names.forEach(n => sig[n] = r.inputs[n] || 0);
    evalAll(); draw();
  });
  el.querySelectorAll('td.ob').forEach(td => td.onclick = e => {
    e.stopPropagation();
    flipBit(+td.parentElement.id.split('-')[1], +td.dataset.j, td);
  });
}

/* click an output bit: the function becomes your own edited table */
function flipBit(i, j, td) {
  if (!fn || !cur || player || es) return;          // not while learning
  const r = cur.truth_table[i];
  const key = cur.input_names.map(n => r.inputs[n] ?? 0).join('');
  const row = parseInt(key, 2);                      // server row order
  const b = fn.bits[j];
  const v = b[row] === '1' ? '0' : '1';
  fn.bits[j] = b.slice(0, row) + v + b.slice(row + 1);
  fn.flipped = fn.flipped || new Set();
  const k = i + ':' + j;
  fn.flipped.has(k) ? fn.flipped.delete(k) : fn.flipped.add(k);
  if (!fn.edited) { fn.edited = true; fn.name = fn.name.replace(/^f\(/, 'edited f('); }
  fn.desc = `${fn.flipped.size} bit${fn.flipped.size === 1 ? '' : 's'} flipped by hand · ${fn.nIn} inputs · ${fn.nOut} outputs`;
  if (cur.n_outputs > 1) r.outputs[cur.output_names[j]] = +v; else r.output = +v;
  td.textContent = v; td.classList.toggle('flipped', fn.flipped.has(k));
  $('def-info').innerHTML = `<b>${esc(fn.name)}</b>${esc(fn.desc)}`;
  $('fb-msg').textContent = 'table edited by hand — press “learn from scratch” (editing the expression starts over)';
  $('status').className = 'status';
  $('status').textContent = 'table edited — press learn from scratch';
}

/* ── live evaluation ────────────────────────────────────────────────── */
function zOf(obj) {
  let z = obj.bias;
  obj.monomials.forEach(m => {
    if (!m.active) return;
    let p = m.weight;
    m.subset.forEach(i => p *= (sig[cur.input_names[i]] || 0));
    z += p;
  });
  return z;
}

function evalAll() {
  if (!cur) return;
  cur.input_names.forEach(n => {
    const d = $('inp-' + n); if (!d) return;
    d.classList.toggle('on', !!sig[n]);
    d.querySelector('span').textContent = sig[n];
  });
  const z = cur.deep ? (outBit(outIdx) ? 1 : -1) : zOf(activeObj());
  if (cur.deep) updateDeepPanels();
  else {
    $('zval').textContent = (z >= 0 ? '+' : '') + z.toFixed(2);
    const pct = Math.min(50, Math.abs(z) / 8 * 50), fill = $('zfill');
    fill.style.width = pct + '%';
    fill.style.left = z >= 0 ? '50%' : (50 - pct) + '%';
    $('zbadge').textContent = z > 0 ? 'fire · z > 0' : 'inhibit · z ≤ 0';
  }

  if (cur.n_outputs > 1) cur.outputs.forEach((o, j) => {
    const bit = cur.deep ? outBit(j) : (zOf(o) > 0 ? 1 : 0);
    const el = $('out-' + o.name); if (!el) return;
    el.classList.toggle('hit', bit === 1);
    el.querySelector('i').textContent = bit;
  });
  const single = $('out-single');
  if (single) { const bit = z > 0 ? 1 : 0; single.classList.toggle('hit', bit === 1); single.querySelector('i').textContent = bit; }

  document.querySelectorAll('#tt tr').forEach(tr => tr.classList.remove('cur'));
  const idx = cur.truth_table.findIndex(r =>
    cur.input_names.every(n => (r.inputs[n] ?? 0) === (sig[n] || 0)));
  const row = $('row-' + idx); if (row) row.classList.add('cur');

  if (!cur.deep) updateTermsBreakdown(activeObj(), z);
}

/* deep peeling: the output's own neuron, and every signal feeding it, on the poked row */
const KIND = { XOR: 'parity', COUNT: 'count digit', THRESHOLD: 'threshold', 'DECISION LIST': 'decision list', AND: 'and' };

function srcName(src) { return 'input' in src ? cur.input_names[src.input] : (nodeById(src.node) || {}).name || '?'; }

function updateDeepPanels() {
  const o = activeObj(), nodes = deepClosure(), root = nodes[nodes.length - 1];
  const fill = $('zfill'), box = $('terms-box');
  $('z-name').textContent = `(${o.name})`;
  if (!root) {
    $('zval').textContent = '—'; fill.style.width = '0%';
    $('zbadge').textContent = cur.deep.live ? 'being learned…' : 'not learned';
    $('f-poly').textContent = cur.deep.live ? $('f-poly').textContent : 'not learned';
    box.innerHTML = ''; $('term-margin').textContent = '—';
    return;
  }
  const v = nodeBit(root.id);
  const ins = root.ins.map(s => ({ name: srcName(s), v: srcBit(s) }));
  $('zval').textContent = `${o.name} = ${v}`;
  // meter: how many of the neuron's inputs are 1 on this row
  const on = ins.filter(i => i.v).length;
  fill.style.left = '0%';
  fill.style.width = (ins.length ? 100 * on / ins.length : 0) + '%';
  $('zbadge').textContent = `${KIND[root.sym] || root.sym.toLowerCase()} of ${ins.length} signal${ins.length === 1 ? '' : 's'} · ${on} on`;
  // the neuron with this row's values substituted
  $('f-poly').textContent = `${root.name} = ${root.def}` +
    (ins.length ? `   ← ${ins.map(i => `${i.name}=${i.v}`).join(' ')} → ${v}` : '');
  // every signal feeding the output, deepest first
  let h = '';
  [...nodes].reverse().forEach(nd => {
    const b = nodeBit(nd.id), isRoot = nd === root;
    h += `<div class="term-row ${b ? 'firing' : ''}" title="${esc(nd.name + ' = ' + nd.def)}">
      <span class="term-sym">${esc(nd.name)}${isRoot ? ' (out)' : ''}</span>
      <span class="term-val">${esc(KIND[nd.sym] || nd.sym.toLowerCase())} · ${nd.ins.length} in</span>
      <span class="term-contrib ${b ? 'pos' : 'zero'}">${b}</span>
    </div>`;
  });
  box.innerHTML = h;
  $('term-margin-k').textContent = 'circuit for this output';
  $('term-margin').textContent = `${nodes.length - 1} hidden · depth ${root.depth}`;
}

function updateTermsBreakdown(obj, z) {
  const box = $('terms-box');
  if (!box || !obj) return;
  const monos = obj.monomials ? obj.monomials.filter(m => m.active) : [];
  let h = '';

  const b = obj.bias ?? 0;
  const bSign = b >= 0 ? '+' : '';
  h += `<div class="term-row firing">
    <span class="term-sym">bias</span>
    <span class="term-val">const</span>
    <span class="term-contrib ${b >= 0 ? 'pos' : 'neg'}">${bSign}${b.toFixed(2)}</span>
  </div>`;

  monos.forEach(m => {
    let p = 1;
    (m.subset || []).forEach(i => { p *= (sig[cur.input_names[i]] || 0); });
    const isFiring = p === 1;
    const contrib = m.weight * p;
    const cSign = contrib >= 0 ? '+' : '';
    const wSign = m.weight >= 0 ? '+' : '';

    h += `<div class="term-row ${isFiring ? 'firing' : ''}">
      <span class="term-sym">${m.name}</span>
      <span class="term-val">${wSign}${m.weight.toFixed(2)} × ${p}</span>
      <span class="term-contrib ${isFiring ? (contrib >= 0 ? 'pos' : 'neg') : 'zero'}">
        ${isFiring ? (cSign + contrib.toFixed(2)) : '0.00'}
      </span>
    </div>`;
  });

  box.innerHTML = h;
  const marginEl = $('term-margin');
  if (marginEl) {
    marginEl.textContent = `${Math.abs(z).toFixed(2)} (${z > 0 ? 'fire' : 'inhibit'})`;
  }
}

function setEach(fn) { cur.input_names.forEach(n => sig[n] = fn(n)); evalAll(); draw(); }

/* ── deep peeling: signal values on the current input row ────────────── */
function rowIndex() {
  const n = cur.input_names.length;
  let r = 0;
  cur.input_names.forEach((nm, i) => { if (sig[nm]) r |= 1 << (n - 1 - i); });
  return r;
}

function hexBit(hex, r) { return (parseInt(hex[r >> 2], 16) >> (3 - (r & 3))) & 1; }

function nodeById(id) {
  if (!cur._byId) { cur._byId = {}; cur.deep.nodes.forEach(nd => cur._byId[nd.id] = nd); }
  return cur._byId[id];
}

function nodeBit(id) {
  const nd = nodeById(id);
  if (!nd) return 0;
  if (nd.bits) return hexBit(nd.bits, rowIndex());
  if (nd.sym === 'XOR') return nd.ins.reduce((a, s) => a ^ srcBit(s), 0);
  if (nd.sym === 'AND') return nd.ins.every(s => srcBit(s) === 1) ? 1 : 0;
  if (nd.sym === 'COUNT') return nd.ins.reduce((a, s) => a + srcBit(s), 0) >= 2 ? 1 : 0;
  return 0;
}

function srcBit(src) { return 'input' in src ? (sig[cur.input_names[src.input]] ? 1 : 0) : nodeBit(src.node); }

function outBit(j) {
  const id = cur.deep && cur.deep.outputs[j];
  return id === null || id === undefined ? 0 : nodeBit(id);
}

/* every signal feeding the active output, in topological (pool) order */
function deepClosure() {
  const root = cur.deep.outputs[outIdx];
  if (root === null || root === undefined) return [];
  return closureOf([root]);
}

function closureOf(ids) {
  const need = new Set(), stack = [...ids];
  while (stack.length) {
    const id = stack.pop();
    if (need.has(id)) continue;
    const nd = nodeById(id); if (!nd) continue;
    need.add(id);
    nd.ins.forEach(x => { if ('node' in x) stack.push(x.node); });
  }
  return cur.deep.nodes.filter(nd => need.has(nd.id));
}

/* ── training curve (loss / accuracy / active terms) ────────────────── */
function drawCurve() {
  if (cur && cur.deep) return drawRounds();
  if (cur && cur.deep === null) { const c = $('curve'); c.getContext('2d').clearRect(0, 0, c.width, c.height); return; }
  const o = activeObj(), h = o.history;
  const canvas = $('curve'), box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth - 36, H = 130;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr);
  x.clearRect(0, 0, W, H);
  if (!h.epoch || h.epoch.length < 2) return;

  const n = h.epoch.length;
  const X = i => 4 + (i / (n - 1)) * (W - 8);
  const maxLoss = Math.max(...h.loss, 1e-6);
  const maxAct = Math.max(...h.active, 1);
  const yL = v => H - 16 - (v / maxLoss) * (H - 30);     // loss: solid
  const yA = v => H - 16 - (v / 100) * (H - 30);          // accuracy: 40% white
  const yT = v => H - 16 - (v / maxAct) * (H - 30);       // active: dotted

  // baseline
  x.strokeStyle = 'rgba(255,255,255,.25)';
  x.beginPath(); x.moveTo(0, H - 15.5); x.lineTo(W, H - 15.5); x.stroke();

  const line = (ys, vals, alpha, dash) => {
    x.save(); x.globalAlpha = alpha; x.strokeStyle = '#fff'; x.lineWidth = 1.6;
    x.setLineDash(dash); x.beginPath();
    vals.forEach((v, i) => i ? x.lineTo(X(i), ys(v)) : x.moveTo(X(i), ys(v)));
    x.stroke(); x.restore();
  };
  line(yT, h.active, .5, [1, 3]);
  line(yA, h.accuracy, .45, [5, 4]);
  line(yL, h.loss, .95, []);

  x.font = '9px JetBrains Mono'; x.textAlign = 'left';
  x.fillStyle = 'rgba(255,255,255,.8)';
  x.fillText(`loss 0→${maxLoss.toFixed(1)}`, 4, 10);
  x.fillStyle = 'rgba(255,255,255,.5)';
  x.fillText('acc %', 120, 10);
  x.fillText('active terms', 190, 10);
  x.fillStyle = 'rgba(255,255,255,.55)';
  x.textAlign = 'right';
  x.fillText(`epoch ${h.epoch[n - 1]}`, W - 4, H - 4);
  x.textAlign = 'left';
  x.fillText('0', 4, H - 4);
}


/* ── peeling rounds: outputs solved (solid) · examples seen (dashed) ─── */
function drawRounds() {
  const live = !!(cur._hist && cur._hist.solved.length), R = live ? cur._hist : cur.deep.rounds;
  const d = { rows_given: live ? (R.examples[0] ?? 0) : cur.deep.rows_given };
  const canvas = $('curve'), box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth - 36, H = 130;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr);
  x.clearRect(0, 0, W, H);
  const solved = [0, ...R.solved], seen = [d.rows_given, ...R.examples];
  const n = solved.length;
  const X = i => 4 + (i / Math.max(n - 1, 1)) * (W - 8);
  const maxSeen = Math.max(...seen, 1);
  const yS = v => H - 16 - (v / 100) * (H - 30);
  const yE = v => H - 16 - (v / maxSeen) * (H - 30);

  x.strokeStyle = 'rgba(255,255,255,.25)';
  x.beginPath(); x.moveTo(0, H - 15.5); x.lineTo(W, H - 15.5); x.stroke();
  const line = (ys, vals, alpha, dash) => {
    x.save(); x.globalAlpha = alpha; x.strokeStyle = '#fff'; x.lineWidth = 1.6;
    x.setLineDash(dash); x.beginPath();
    vals.forEach((v, i) => i ? x.lineTo(X(i), ys(v)) : x.moveTo(X(i), ys(v)));
    x.stroke(); x.restore();
    vals.forEach((v, i) => { x.beginPath(); x.arc(X(i), ys(v), 2.2, 0, Math.PI * 2); x.fillStyle = `rgba(255,255,255,${alpha})`; x.fill(); });
  };
  line(yE, seen, .45, [5, 4]);
  line(yS, solved, .95, []);

  x.font = '9px JetBrains Mono'; x.textAlign = 'left';
  x.fillStyle = 'rgba(255,255,255,.8)';
  x.fillText(`outputs solved 0→100%`, 4, 10);
  x.fillStyle = 'rgba(255,255,255,.5)';
  x.fillText(`examples seen ${d.rows_given}→${maxSeen}`, 170, 10);
  x.fillStyle = 'rgba(255,255,255,.55)';
  x.textAlign = 'right';
  x.fillText(live ? `step ${R.round.length}` : `round ${R.round.length ? R.round[R.round.length - 1] : 0}`, W - 4, H - 4);
  x.textAlign = 'left';
  x.fillText('start', 4, H - 4);
}

/* ── discovered circuit: classic gate silhouettes, white ink on blue ─── */
function prod(m) {
  let v = 1;
  m.subset.forEach(i => v *= (sig[cur.input_names[i]] || 0));
  return v;
}

function wire(x, pts, live) {
  x.beginPath();
  x.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) x.lineTo(pts[i][0], pts[i][1]);
  x.strokeStyle = live ? 'rgba(255,255,255,.85)' : 'rgba(255,255,255,.16)';
  x.lineWidth = 1.4;
  x.stroke();
}

function dot(x, cx, cy, r) {
  x.beginPath(); x.arc(cx, cy, r, 0, Math.PI * 2);
  x.fillStyle = 'rgba(255,255,255,.75)'; x.fill();
}

function andGate(x, left, cy, w, h, fired) {
  const r = h / 2;
  x.beginPath();
  x.moveTo(left, cy - r);
  x.lineTo(left + w - r, cy - r);
  x.arc(left + w - r, cy, r, -Math.PI / 2, Math.PI / 2);
  x.lineTo(left, cy + r);
  x.closePath();
  x.fillStyle = fired ? '#ffffff' : 'rgba(255,255,255,.26)';
  x.fill();
}

function truncate(x, s, maxW) {
  if (x.measureText(s).width <= maxW) return s;
  let t = s;
  while (t.length > 1 && x.measureText(t + '…').width > maxW) t = t.slice(0, -1);
  return t + '…';
}

function draw() {
  if (!cur) return;
  if (cur.deep !== undefined) return drawDeep();
  const canvas = $('cv'), box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth, H = 360;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr);
  x.clearRect(0, 0, W, H);

  const o = activeObj();
  const ms = [...o.monomials.filter(m => Math.abs(m.weight) >= 0.05)]
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, GATE_CAP);
  const n = cur.input_names.length, m = ms.length;
  const cy = H / 2;

  const xIn = 44, xOut = W - 40, rOut = 17;
  const sumW = 58, xSum = W - 150;

  const spreadIn = Math.min(H * .58, n * 54);
  const inY = cur.input_names.map((_, i) => cy - spreadIn / 2 + (i + .5) * (spreadIn / n));
  const rIn = Math.max(9, Math.min(15, spreadIn / n / 2 - 5));

  const spreadM = Math.min(H * .78, Math.max(m, 1) * 46);
  const moY = ms.map((_, j) => cy - spreadM / 2 + (j + .5) * (spreadM / m));
  const gateH = m ? Math.max(18, Math.min(30, spreadM / m - 8)) : 30;

  const xGate = Math.max(xIn + rIn + 78, W * 0.26);
  x.font = '600 10px JetBrains Mono';
  const gwCap = Math.max(56, xSum - xGate - 90);
  const gws = ms.map(mo => Math.min(Math.max(56, x.measureText(mo.name).width + 26), gwCap));
  const gwMax = m ? Math.max(...gws) : 0;

  const sumH = Math.min(H - 46, Math.max(46, (m + 1) * 11 + 16));
  const sumTop = cy - sumH / 2;
  const sumInY = k => sumTop + (k + 1) * sumH / (m + 1);

  /* input rails with taps, input → product gates */
  const conns = [];
  ms.forEach((mo, j) => mo.subset.forEach(idx => conns.push({ idx, j, y: moY[j] })));
  const K = conns.length;
  const tapSpan = xGate - (xIn + rIn) - 26;
  conns.forEach((c, k) => {
    c.tx = (xIn + rIn + 12) + (K > 1 ? k * tapSpan / (K - 1) : tapSpan / 2);
  });
  const maxTap = {};
  conns.forEach(c => maxTap[c.idx] = Math.max(maxTap[c.idx] ?? 0, c.tx));

  const busEndX = xGate - 14;
  cur.input_names.forEach((nm, i) => {
    const on = !!sig[nm];
    if (maxTap[i] !== undefined) {
      wire(x, [[xIn + rIn - 1, inY[i]], [maxTap[i], inY[i]]], on);
    } else {
      // Input not used by this output bit: draw clean continuous dashed line across the bus
      x.save();
      x.beginPath();
      x.setLineDash([3, 4]);
      x.moveTo(xIn + rIn - 1, inY[i]);
      x.lineTo(busEndX, inY[i]);
      x.strokeStyle = on ? 'rgba(255,255,255,.35)' : 'rgba(255,255,255,.12)';
      x.lineWidth = 1.0;
      x.stroke();
      x.setLineDash([]);
      x.font = '8px JetBrains Mono';
      x.fillStyle = 'rgba(255,255,255,.28)';
      x.textAlign = 'right';
      x.textBaseline = 'middle';
      x.fillText(`unused by ${o.name}`, busEndX - 4, inY[i] - 5);
      x.restore();
    }
  });
  const tapR = Math.max(1.3, Math.min(2.4, (tapSpan / Math.max(K - 1, 1)) * .4));
  conns.forEach(c => {
    const on = !!sig[cur.input_names[c.idx]];
    wire(x, [[c.tx, inY[c.idx]], [c.tx, c.y], [xGate + 1, c.y]], on);
    dot(x, c.tx, inY[c.idx], tapR);
  });

  /* product gates → threshold */
  const t2span = xSum - (xGate + gwMax) - 34;
  ms.forEach((mo, j) => {
    const gr = xGate + gws[j];
    const t2 = (xGate + gwMax + 14) + (m > 1 ? j * t2span / (m - 1) : t2span / 2);
    wire(x, [[gr - 1, moY[j]], [t2, moY[j]], [t2, sumInY(j)], [xSum - 1, sumInY(j)]], prod(mo) === 1);
  });

  /* threshold → output */
  const z = zOf(o);
  wire(x, [[xSum + sumW, cy], [xOut - rOut, cy]], z > 0);

  /* input nodes */
  cur.input_names.forEach((nm, i) => {
    const on = !!sig[nm], y = inY[i];
    x.beginPath(); x.arc(xIn, y, rIn, 0, Math.PI * 2);
    if (on) { x.fillStyle = '#fff'; x.fill(); }
    else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.4; x.stroke(); }
    x.font = (rIn >= 13 ? '600 10.5px ' : '600 8.5px ') + 'JetBrains Mono';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = on ? '#2e3f9e' : 'rgba(255,255,255,.85)';
    x.fillText(truncate(x, nm, rIn * 2 - 6), xIn, y + .5);
  });

  /* product gates */
  ms.forEach((mo, j) => {
    const fired = prod(mo) === 1, gw = gws[j], gy = moY[j];
    andGate(x, xGate, gy, gw, gateH, fired);
    x.font = '600 10px JetBrains Mono';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = fired ? '#2e3f9e' : 'rgba(255,255,255,.88)';
    x.fillText(truncate(x, mo.name, gw - gateH / 2 - 12), xGate + (gw - gateH / 2) / 2, gy + .5);
    x.font = '8.5px JetBrains Mono'; x.textAlign = 'left';
    x.fillStyle = 'rgba(255,255,255,.6)';
    x.fillText((mo.weight > 0 ? '+' : '') + (+mo.weight).toFixed(2), xGate + gw + 8, gy - gateH / 2 - 5);
  });

  /* threshold gate */
  x.beginPath(); x.roundRect(xSum, sumTop, sumW, sumH, 10);
  x.fillStyle = z > 0 ? 'rgba(255,255,255,.95)' : 'rgba(255,255,255,.30)';
  x.fill();
  x.font = '700 17px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = z > 0 ? '#2e3f9e' : '#fff';
  x.fillText('Σ', xSum + sumW / 2, cy - 7);
  x.font = '9.5px JetBrains Mono';
  x.fillStyle = z > 0 ? 'rgba(46,63,158,.85)' : 'rgba(255,255,255,.8)';
  x.fillText('≥ 0', xSum + sumW / 2, cy + 9);
  x.font = '9.5px JetBrains Mono';
  x.fillStyle = 'rgba(255,255,255,.7)';
  x.fillText('z=' + (z >= 0 ? '+' : '') + z.toFixed(2), xSum + sumW / 2, sumTop + sumH + 13);

  /* output node */
  const bit = z > 0 ? 1 : 0;
  x.beginPath(); x.arc(xOut, cy, rOut, 0, Math.PI * 2);
  if (bit) { x.fillStyle = '#fff'; x.fill(); }
  else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.6; x.stroke(); }
  x.font = '700 14px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = bit ? '#2e3f9e' : 'rgba(255,255,255,.85)';
  x.fillText(String(bit), xOut, cy + .5);
  x.font = '600 9.5px JetBrains Mono';
  x.fillStyle = 'rgba(255,255,255,.7)';
  x.fillText(truncate(x, o.name, 76), xOut, cy + rOut + 13);

  if (cur.n_outputs > 1) {
    x.font = '600 10px JetBrains Mono';
    x.textAlign = 'center';
    x.textBaseline = 'middle';
    x.fillStyle = 'rgba(255,255,255,.65)';
    x.fillText(`OUTPUT BIT: ${o.name} (${outIdx + 1}/${cur.n_outputs}) — click tabs above [${cur.output_names.join(', ')}] to view each bit's circuit`, (xGate + xSum) / 2, 16);
  } else if (!m) {
    x.font = '10px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = 'rgba(255,255,255,.5)';
    x.fillText('random weights — no terms ≥ 0.05 yet', (xGate + xSum) / 2, 18);
  }
}


/* ── deep peeling circuit: inputs → hidden signals by depth → output ─── */
const COL_CAP = 9;      // signals drawn per column
let hitBoxes = [];      // [x0, y0, x1, y1, text] for the hover note

function boxGate(x, left, cy, w, h, fired, sym) {
  x.beginPath(); x.roundRect(left, cy - h / 2, w, h, 9);
  x.fillStyle = fired ? 'rgba(255,255,255,.95)' : 'rgba(255,255,255,.30)';
  x.fill();
  x.font = '700 13px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = fired ? '#2e3f9e' : '#fff';
  x.fillText(sym, left + w / 2, cy + .5);
}

const SYM = { XOR: '⊕', COUNT: '#', THRESHOLD: 'θ', 'DECISION LIST': 'if' };

function drawDeep() {
  const canvas = $('cv'), box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth, H = 360;
  canvas.width = W * dpr; canvas.height = H * dpr;
  canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr);
  x.clearRect(0, 0, W, H);
  hitBoxes = [];

  const o = activeObj();
  let nodes = cur.deep ? deepClosure() : [];
  /* while an output is being fitted: a searching neuron over the candidate signals */
  const L = cur._live, now = performance.now();
  const searching = !!(cur.deep && L && L.phase === 'try' && L.out === outIdx && !nodes.length);
  if (searching) {
    nodes = closureOf(L.tries.filter(t => 'node' in t).map(t => t.node));
    const dmax = Math.max(0, ...nodes.map(nd => nd.depth));
    nodes.push({ id: '?', name: o.name, sym: 'SEARCH', label: '?', def: 'searching for one exact neuron over these signals',
                 ins: L.tries, depth: dmax + 1, ghost: true });
  }
  const root = nodes.length ? nodes[nodes.length - 1] : null;
  const totalIn = cur.input_names.length, cy = H / 2;
  const xIn = 44, xOut = W - 40, rOut = 17;

  /* columns: hidden signals by depth; cap visible depth columns for wide circuits */
  const hidden = nodes.filter(nd => nd !== root);
  const depths = [...new Set(hidden.map(nd => nd.depth))].sort((a, b) => a - b);
  let cols = depths.map(dp => hidden.filter(nd => nd.depth === dp));
  const skippedCols = Math.max(0, cols.length - 7);
  if (skippedCols > 0) cols = cols.slice(-7);

  /* inputs: show all for small circuits, or active/windowed inputs for wide circuits */
  const visNodes = [...cols.flat(), ...(root ? [root] : [])];
  let shownIdx;
  if (totalIn <= 16) {
    shownIdx = cur.input_names.map((_, i) => i);
  } else {
    const refIn = new Set();
    visNodes.forEach(nd => nd.ins.forEach(s => { if ('input' in s) refIn.add(s.input); }));
    shownIdx = [...refIn].sort((a, b) => a - b).slice(0, 14);
    if (!shownIdx.length) shownIdx = [0, 1, 2, 3];
  }
  const n = shownIdx.length;
  const spreadIn = Math.min(H * .7, n * 54);
  const inY = {};
  shownIdx.forEach((origIdx, k) => {
    inY[origIdx] = cy - spreadIn / 2 + (k + .5) * (spreadIn / n);
  });
  const rIn = Math.max(9, Math.min(15, spreadIn / n / 2 - 5));

  const xRoot = W - 150, rootW = 58;
  const xFirst = Math.max(xIn + rIn + 80, W * 0.22);
  const colGap = cols.length ? (xRoot - 40 - xFirst) / cols.length : 0;
  const pos = {};   // node id → {x, y, w, h}
  x.font = '600 10px JetBrains Mono';
  cols.forEach((col, c) => {
    const shown = col.slice(0, COL_CAP);
    const spread = Math.min(H * .78, shown.length * 46);
    const gh = Math.max(18, Math.min(30, spread / shown.length - 10));
    shown.forEach((nd, k) => {
      const isAnd = nd.sym === 'AND';
      const room = Math.max(22, colGap - 22);   // gates never overlap the next column
      const w = isAnd ? Math.min(Math.max(48, x.measureText(nd.label).width + 26), room) : Math.min(40, room);
      pos[nd.id] = { x: xFirst + c * colGap, y: cy - spread / 2 + (k + .5) * (spread / shown.length), w, h: gh };
    });
    if (col.length > shown.length) {
      x.font = '9px JetBrains Mono'; x.textAlign = 'left'; x.fillStyle = 'rgba(255,255,255,.5)';
      x.fillText(`+${col.length - shown.length} more`, xFirst + c * colGap, cy + spread / 2 + 14);
    }
  });
  if (root) {
    const ins = root.ins.length;
    pos[root.id] = { x: xRoot, y: cy, w: rootW, h: Math.min(H - 46, Math.max(46, (ins + 1) * 11 + 16)) };
  }

  /* wires: each signal's inputs enter its left edge at evenly spaced heights */
  const usedIn = new Set();
  const edges = [];
  visNodes.forEach(nd => {
    const p = pos[nd.id]; if (!p) return;
    nd.ins.forEach((src, k) => {
      const sp = 'input' in src ? null : pos[src.node];
      if ('input' in src && !(src.input in inY)) return;
      if (!('input' in src) && !sp) return;   // source not drawn (column cap or earlier stage)
      if ('input' in src) usedIn.add(src.input);
      const ty = p.y - p.h / 2 + (k + 1) * p.h / (nd.ins.length + 1);
      edges.push({ src, sp, p, ty, ghost: !!nd.ghost, k });
    });
  });
  /* vertical runs spread across the gap in front of each target */
  const byTarget = {};
  edges.forEach(e => (byTarget[e.p.x] = byTarget[e.p.x] || []).push(e));
  Object.values(byTarget).forEach(list => list.forEach((e, k) => {
    /* an input turns down just in front of its gate, so long input wires stay on their own row */
    const gapL = e.sp ? e.sp.x + e.sp.w : Math.max(xIn + rIn, e.p.x - colGap + 46);
    const span = Math.max(10, e.p.x - gapL - 24);
    e.vx = gapL + 12 + (list.length > 1 ? k * span / (list.length - 1) : span / 2);
  }));
  edges.forEach(e => {
    const live = srcBit(e.src) === 1;
    const sx = e.sp ? e.sp.x + e.sp.w : xIn + rIn - 1, sy = e.sp ? e.sp.y : inY[e.src.input];
    const pts = [[sx, sy], [e.vx, sy], [e.vx, e.ty], [e.p.x + 1, e.ty]];
    if (e.ghost) {
      /* candidate wire: its strength flickers while the learner searches */
      const a = .06 + .62 * Math.pow(Math.abs(Math.sin(now / 260 * (1 + (e.k % 5) * .23) + e.k * 1.91)), 3);
      x.save(); x.globalAlpha = a; wire(x, pts, true); x.restore();
    } else wire(x, pts, live);
    if (!e.sp) dot(x, e.vx, sy, 1.8);
  });

  if (skippedCols > 0 && cols.length && cols[0].length) {
    const firstNd = cols[0][0], fp = pos[firstNd.id];
    if (fp) {
      x.save(); x.font = '8.5px JetBrains Mono'; x.fillStyle = 'rgba(255,255,255,.5)';
      x.textAlign = 'left'; x.textBaseline = 'middle';
      x.fillText(`← ${skippedCols} earlier carry stage${skippedCols === 1 ? '' : 's'}`, fp.x, H - 16);
      x.restore();
    }
  }

  /* inputs not used by this output: dashed, as before */
  shownIdx.forEach(i => {
    if (usedIn.has(i) || !root) return;
    const nm = cur.input_names[i];
    const on = !!sig[nm];
    x.save(); x.beginPath(); x.setLineDash([3, 4]);
    x.moveTo(xIn + rIn - 1, inY[i]); x.lineTo(xFirst - 14, inY[i]);
    x.strokeStyle = on ? 'rgba(255,255,255,.35)' : 'rgba(255,255,255,.12)';
    x.lineWidth = 1.0; x.stroke(); x.setLineDash([]);
    x.font = '8px JetBrains Mono'; x.fillStyle = 'rgba(255,255,255,.28)';
    x.textAlign = 'right'; x.textBaseline = 'middle';
    x.fillText(`unused by ${o.name}`, xFirst - 18, inY[i] - 5);
    x.restore();
  });

  /* input nodes */
  shownIdx.forEach(i => {
    const nm = cur.input_names[i];
    const on = !!sig[nm], y = inY[i];
    x.beginPath(); x.arc(xIn, y, rIn, 0, Math.PI * 2);
    if (on) { x.fillStyle = '#fff'; x.fill(); }
    else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.4; x.stroke(); }
    x.font = (rIn >= 13 ? '600 10.5px ' : '600 8.5px ') + 'JetBrains Mono';
    x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = on ? '#2e3f9e' : 'rgba(255,255,255,.85)';
    x.fillText(truncate(x, nm, rIn * 2 - 6), xIn, y + .5);
  });
  if (totalIn > shownIdx.length) {
    x.font = '8.5px JetBrains Mono'; x.textAlign = 'center'; x.fillStyle = 'rgba(255,255,255,.45)';
    x.fillText(`+${totalIn - shownIdx.length} more`, xIn, cy + spreadIn / 2 + 14);
  }

  /* hidden signals */
  hidden.forEach(nd => {
    const p = pos[nd.id]; if (!p) return;
    const fired = nodeBit(nd.id) === 1;
    if (nd.sym === 'AND') {
      andGate(x, p.x, p.y, p.w, p.h, fired);
      x.font = '600 10px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
      x.fillStyle = fired ? '#2e3f9e' : 'rgba(255,255,255,.88)';
      x.fillText(truncate(x, nd.label, p.w - p.h / 2 - 10), p.x + (p.w - p.h / 2) / 2, p.y + .5);
    } else {
      boxGate(x, p.x, p.y, p.w, p.h, fired, nd.sym === 'COUNT' ? nd.label : (SYM[nd.sym] || nd.label));
    }
    x.font = '8.5px JetBrains Mono'; x.textAlign = 'left'; x.textBaseline = 'alphabetic';
    x.fillStyle = 'rgba(255,255,255,.6)';
    x.fillText(nd.name, p.x + 2, p.y - p.h / 2 - 4);
    hitBoxes.push([p.x, p.y - p.h / 2, p.x + p.w, p.y + p.h / 2, `${nd.name} = ${nd.def}`]);
  });

  /* the output's neuron and the output node */
  const bit = root && !root.ghost ? nodeBit(root.id) : 0;
  if (root && root.ghost) {
    const p = pos[root.id], pulse = .5 + .5 * Math.sin(now / 180);
    x.save(); x.setLineDash([4, 4]); x.lineDashOffset = -now / 40;
    x.beginPath(); x.roundRect(p.x, p.y - p.h / 2, p.w, p.h, 10);
    x.strokeStyle = `rgba(255,255,255,${.45 + .4 * pulse})`; x.lineWidth = 1.6; x.stroke(); x.restore();
    x.font = '700 17px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = 'rgba(255,255,255,.9)';
    x.fillText('?', p.x + p.w / 2, cy - 7);
    x.font = '9.5px JetBrains Mono'; x.fillStyle = 'rgba(255,255,255,.7)';
    x.fillText('search', p.x + p.w / 2, cy + 9);
    x.save(); x.setLineDash([3, 4]); wire(x, [[p.x + p.w, cy], [xOut - rOut, cy]], false); x.restore();
  } else if (root) {
    const p = pos[root.id];
    x.beginPath(); x.roundRect(p.x, p.y - p.h / 2, p.w, p.h, 10);
    x.fillStyle = bit ? 'rgba(255,255,255,.95)' : 'rgba(255,255,255,.30)';
    x.fill();
    x.font = '700 17px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = bit ? '#2e3f9e' : '#fff';
    const sym = root.sym === 'AND' ? '∧' : root.sym === 'COUNT' ? root.label : (SYM[root.sym] || root.label);
    x.fillText(sym, p.x + p.w / 2, cy - 7);
    x.font = '9.5px JetBrains Mono';
    x.fillStyle = bit ? 'rgba(46,63,158,.85)' : 'rgba(255,255,255,.8)';
    x.fillText(root.sym.toLowerCase().slice(0, 9), p.x + p.w / 2, cy + 9);
    hitBoxes.push([p.x, p.y - p.h / 2, p.x + p.w, p.y + p.h / 2, `${root.name} = ${root.def}`]);
    wire(x, [[p.x + p.w, cy], [xOut - rOut, cy]], bit === 1);
  }
  x.beginPath(); x.arc(xOut, cy, rOut, 0, Math.PI * 2);
  if (bit) { x.fillStyle = '#fff'; x.fill(); }
  else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.6; x.stroke(); }
  x.font = '700 14px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = bit ? '#2e3f9e' : 'rgba(255,255,255,.85)';
  x.fillText(String(bit), xOut, cy + .5);
  x.font = '600 9.5px JetBrains Mono';
  x.fillStyle = 'rgba(255,255,255,.7)';
  x.fillText(truncate(x, o.name, 76), xOut, cy + rOut + 13);

  x.font = '600 10px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = 'rgba(255,255,255,.65)';
  const mid = (xFirst + xRoot) / 2;
  if (!cur.deep) x.fillText('peeling…', mid, 18);
  else if (searching)
    x.fillText(truncate(x, `${o.name}: trying ${L.tries.length} signals${hidden.length ? ` · ${hidden.length} hidden so far` : ''}`, W - 40), mid, 16);
  else if (cur.deep.live && !root) x.fillText(`${o.name}: waiting — the pool is growing`, mid, 18);
  else if (!root) x.fillText(`${o.name}: unsolved — give the learner more examples`, mid, 18);
  else if (cur.n_outputs > 1)
    x.fillText(truncate(x, `${o.name} (${outIdx + 1}/${cur.n_outputs}) · ${hidden.length} hidden · depth ${root.depth}`, W - 40), mid, 16);
  else x.fillText(`${hidden.length} hidden signal${hidden.length === 1 ? '' : 's'} · depth ${root.depth}`, mid, 16);
}

/* hover a gate: its definition in the canvas tooltip */
document.addEventListener('DOMContentLoaded', () => {
  const cv = $('cv');
  if (!cv) return;
  cv.addEventListener('mousemove', e => {
    const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    const hit = hitBoxes.find(b => px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]);
    cv.title = hit ? hit[4] : '';
    cv.style.cursor = hit ? 'help' : '';
  });
});

/* ════════════════════════════════════════════════════════════════════════════
   BOOLEAN SAT NEURAL SOLVER & CONTINUOUS FACTOR GRAPH ENGINE
   ════════════════════════════════════════════════════════════════════════════ */
let currentMode = 'atlas';

function initModeNav() {
  const btnAtlas = $('mode-atlas');
  const btnSat = $('mode-sat');
  if (!btnAtlas || !btnSat) return;

  btnAtlas.onclick = () => switchMode('atlas');
  btnSat.onclick = () => switchMode('sat');
}

function switchMode(mode) {
  wideStudio.pause();
  currentMode = mode;
  const vAtlas = $('view-atlas');
  const vSat = $('view-sat');
  const mAtlas = $('mode-atlas');
  const mSat = $('mode-sat');

  if (mode === 'atlas') {
    mAtlas.classList.add('active');
    mSat.classList.remove('active');
    vAtlas.style.display = 'block';
    vSat.classList.remove('active');
    if (cur) { draw(); drawCurve(); }
  } else {
    mSat.classList.add('active');
    mAtlas.classList.remove('active');
    vAtlas.style.display = 'none';
    vSat.classList.add('active');
    setTimeout(() => {
      satDrawCanvas();
      satDrawCurve();
      if (!sat.res && !satEs && !satPlayer && !es) satLearn();   // learn the example on first visit
    }, 25);
  }
}

/* example formulas (clauses: signed 1-based variable indices) */
function satExample(k) {
  if (k === 'php') {          // 3 pigeons, 2 holes: p_ij = pigeon i sits in hole j — unsatisfiable
    const v = (i, j) => (i - 1) * 2 + j;
    const cl = [[v(1, 1), v(1, 2)], [v(2, 1), v(2, 2)], [v(3, 1), v(3, 2)]];
    for (let j = 1; j <= 2; j++) for (let i = 1; i <= 3; i++) for (let k2 = i + 1; k2 <= 3; k2++) cl.push([-v(i, j), -v(k2, j)]);
    return { name: 'pigeonhole: 3 pigeons, 2 holes', varNames: ['p11', 'p12', 'p21', 'p22', 'p31', 'p32'], clauses: cl };
  }
  if (k === 'color') {        // triangle, colours r g b: every vertex coloured, neighbours differ
    const names = [], v = (u, c) => (u - 1) * 3 + c;
    for (let u = 1; u <= 3; u++) for (const c of 'rgb') names.push(c + u);
    const cl = [[v(1, 1), v(1, 2), v(1, 3)], [v(2, 1), v(2, 2), v(2, 3)], [v(3, 1), v(3, 2), v(3, 3)]];
    for (const [a, b] of [[1, 2], [1, 3], [2, 3]]) for (let c = 1; c <= 3; c++) cl.push([-v(a, c), -v(b, c)]);
    return { name: 'triangle 3-colouring', varNames: names, clauses: cl };
  }
  if (k === 'one') {
    const cl = [[1, 2, 3, 4]];
    for (let i = 1; i <= 4; i++) for (let j = i + 1; j <= 4; j++) cl.push([-i, -j]);
    return { name: 'exactly one of x1..x4', varNames: ['x1', 'x2', 'x3', 'x4'], clauses: cl };
  }
  const nvEl = $('s-sat-vars');
  const nv = Math.max(2, Math.min(16, Math.trunc(+(nvEl ? nvEl.value : 5)) || 5));
  const nc = Math.max(4, Math.min(28, Math.round(nv * 2.8)));
  const g = generateRandom3Sat(nv, nc);
  return { name: `random 3-sat · ${nv} variables · ${nc} clauses`, varNames: g.varNames, clauses: g.clauses };
}

let sat = { name: '', varNames: [], clauses: [], x: [], res: null, live: null, hist: null };
let satEs = null, satFrames = [], satPlayer = null, satPending = null, satFlick = null;

function initSatSolver() {
  $('btn-sat-parse').onclick = () => {
    try {
      const p = parseCNFText($('sat-cnf-input').value);
      satLoad({ name: 'your formula', varNames: p.varNames, clauses: p.clauses });
    } catch (e) { satMsg(e.message, true); }
  };
  $('btn-sat-rand3').onclick = () => satLoad(satExample('random'));
  if ($('s-sat-vars')) {
    $('s-sat-vars').onchange = () => satLoad(satExample('random'));
    $('s-sat-vars').onkeydown = e => { if (e.key === 'Enter') satLoad(satExample('random')); };
  }
  document.querySelectorAll('.sat-try i').forEach(el => el.onclick = () => satLoad(satExample(el.dataset.k)));
  $('s-sat-examples').addEventListener('input', e => { $('v-sat-examples').textContent = e.target.value + '%'; });
  $('btn-sat-learn').onclick = () => satLearn();
  $('btn-sat-rand').onclick = () => satSetX(() => Math.random() > .5 ? 1 : 0);
  $('btn-sat-zero').onclick = () => satSetX(() => 0);
  $('btn-sat-flip').onclick = () => satSetX((_, i) => 1 - sat.x[i]);
  satLoad(satExample('one'), false);
}

function satMsg(t, bad) { const st = $('sat-status'); st.className = 'status' + (bad ? ' err' : ''); st.textContent = t; }

function satLoad(f, learn = true) {
  if (satEs) { satEs.close(); satEs = null; }
  satStopPlayer();
  if (f.varNames.length > MAX_INPUTS) { satMsg(`${f.varNames.length} variables; the studio checks every assignment, so it takes at most ${MAX_INPUTS}`, true); return; }
  if ((f.clauses.length + 1) * (1 << f.varNames.length) > 1500000) { satMsg('too many clauses for this many variables — use fewer', true); return; }
  if ($('s-sat-vars')) $('s-sat-vars').value = f.varNames.length;
  sat = { name: f.name, varNames: f.varNames, clauses: f.clauses, x: f.varNames.map(() => 0), res: null, live: null, hist: null };
  $('sat-cnf-input').value = f.clauses.map(c => '(' + c.map(l => (l < 0 ? '~' : '') + f.varNames[Math.abs(l) - 1]).join(' | ') + ')').join(' & ');
  $('sat-info').innerHTML = `<b>${esc(f.name)}</b>${f.varNames.length} variables · ${f.clauses.length} clauses · ${2 ** f.varNames.length} assignments`;
  $('sat-name').textContent = f.name;
  $('sat-desc').textContent = `${f.varNames.length} variables · ${f.clauses.length} clauses`;
  $('sat-f-cnf').textContent = f.clauses.map(satClauseText).join(' ∧ ');
  $('sat-f-net').textContent = '—'; $('sat-f-check').textContent = '—';
  $('sat-models').innerHTML = ''; $('sat-model-count').textContent = '';
  satMsg('not learned yet');
  satBuildVars(); satRefresh();
  if (learn) satLearn();
}

function satClauseText(c) {
  return '(' + c.map(l => (l < 0 ? '¬' : '') + sat.varNames[Math.abs(l) - 1]).join(' ∨ ') + ')';
}

/* the truth table the learner gets: every clause's value, then the formula's */
function satTable() {
  const n = sat.varNames.length, rows = 1 << n;
  const cols = sat.clauses.map(() => []), all = [];
  for (let r = 0; r < rows; r++) {
    const x = i => (r >> (n - 1 - i)) & 1;
    let ok = 1;
    sat.clauses.forEach((c, j) => {
      const v = c.some(l => l > 0 ? x(l - 1) : !x(-l - 1)) ? 1 : 0;
      cols[j].push(v); ok &= v;
    });
    all.push(ok);
  }
  return [...cols.map(c => c.join('')), all.join('')];
}

async function satLearn() {
  if (satEs) { satEs.close(); satEs = null; }
  satStopPlayer();
  sat.res = null; sat.live = null; sat.hist = { solved: [], rows: [] };
  $('btn-sat-learn').disabled = true;
  $('sat-status').className = 'status training';
  $('sat-status').textContent = 'connecting…';

  const onames = [...sat.clauses.map((_, j) => 'C' + (j + 1)), 'sat'];
  const desc = `${sat.varNames.length} variables · ${sat.clauses.length} clauses`;
  const bits = satTable();
  let url;
  try {
    if (sat.varNames.length > 8 || (sat.clauses.length + 1) * (1 << sat.varNames.length) > 8000) {
      const payload = {
        custom: {
          n_inputs: sat.varNames.length, bitstrings: bits,
          input_names: sat.varNames, output_names: onames,
          name: sat.name, description: desc,
        },
        examples: +$('s-sat-examples').value,
        queries: $('s-sat-queries').checked,
      };
      const res = await fetch('/api/prepare', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'failed to prepare SAT job');
      url = '/api/train_stream?job=' + encodeURIComponent(data.job);
    } else {
      const q = new URLSearchParams();
      q.set('examples', $('s-sat-examples').value);
      q.set('queries', $('s-sat-queries').checked ? '1' : '0');
      q.set('n', sat.varNames.length);
      bits.forEach(b => q.append('bits', b));
      q.set('names', sat.varNames.join(','));
      q.set('onames', onames.join(','));
      q.set('name', sat.name);
      q.set('desc', desc);
      url = '/api/train_stream?' + q.toString();
    }
  } catch (e) {
    satMsg(e.message, true); $('btn-sat-learn').disabled = false; return;
  }

  satEs = new EventSource(url);
  satEs.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.t === 'start') {
      $('sat-status').textContent = `learning from ${m.examples}% of the assignments` + (m.queries ? ' + queries' : '') + '…';
    } else if (m.t === 'frame') {
      satFrames.push(m); if (!satPlayer) satPump();
    } else if (m.t === 'done') {
      if (satEs) { satEs.close(); satEs = null; }
      satPending = m.result; if (!satPlayer) satPump();
    } else if (m.t === 'error') {
      if (satEs) { satEs.close(); satEs = null; }
      satStopPlayer(); satMsg(m.message, true); $('btn-sat-learn').disabled = false;
    }
  };
  satEs.onerror = () => { if (satEs) { satEs.close(); satEs = null; } satMsg('stream error — check the server', true); $('btn-sat-learn').disabled = false; };
}

function satStopPlayer() {
  satFrames = []; satPending = null;
  if (satPlayer) { clearTimeout(satPlayer); satPlayer = null; }
  if (satFlick) { clearTimeout(satFlick); satFlick = null; }
}

function satPump() {
  satPlayer = null;
  if (satFrames.length) {
    const f = satFrames.shift();
    satShowFrame(f);
    const d = Math.max(150, Math.min(550, 6000 / (satFrames.length + 4)));
    satPlayer = setTimeout(satPump, f.phase === 'try' ? d * 1.5 : d);
  } else if (satPending) {
    const r = satPending; satPending = null; satFinish(r);
  }
}

function satShowFrame(f) {
  sat.live = f; sat._byId = null;
  const m = sat.clauses.length;
  sat.hist.solved.push(Math.round(100 * f.solved / (m + 1)));
  sat.hist.rows.push(f.rows);
  const nm = j => j === m ? 'sat' : 'C' + (j + 1);
  const st = $('sat-status'); st.className = 'status training';
  if (f.phase === 'try') st.textContent = `fitting ${nm(f.out)} · searching one neuron over ${f.tries.length} signals · ${f.rows} assignments seen`;
  else if (f.phase === 'solved') st.textContent = `${nm(f.out)} locked in · ${f.solved}/${m + 1} learned`;
  else st.textContent = `peeling · ${f.solved}/${m + 1} learned · ${f.rows} assignments seen`;
  $('sat-step-count').textContent = `${f.solved}/${m + 1} learned`;
  satRefresh();
  if (f.phase === 'try' && !satFlick) {
    const loop = () => { satFlick = null; if (!(sat.live && sat.live.phase === 'try' && !sat.res)) return; satDrawCanvas(); satFlick = setTimeout(loop, 70); };
    loop();
  }
}

function satFinish(r) {
  if (satFlick) { clearTimeout(satFlick); satFlick = null; }
  sat.res = r; sat.live = { phase: 'done', nodes: r.deep.nodes, outputs: r.deep.outputs, tries: [] }; sat._byId = null;
  $('btn-sat-learn').disabled = false;
  const d = r.deep, m = sat.clauses.length, so = r.outputs[m];
  const seen = `${d.rows_given}/${d.rows_total} assignments` + (d.membership ? ` + ${d.queries} queries` : '');
  const st = $('sat-status');
  st.className = d.proven ? 'status ok' : 'status err';
  st.innerHTML = d.proven
    ? `<b>formula learned exactly</b> · checked on all ${d.rows_total} assignments ✓ · from ${seen} · ${d.hidden} hidden signals`
    : `<b>${d.proven_outputs}/${m + 1} learned exactly</b> · from ${seen} — try more assignments`;
  $('sat-step-count').textContent = `${d.proven_outputs}/${m + 1} exact`;
  $('sat-f-net').textContent = so.definition ? so.definition.split('\n').slice(-1)[0] : 'sat: not learned';
  satModels();
  satRefresh();
}

/* the learned circuit's satisfying assignments (exact when "sat" was proven) */
function satModels() {
  const m = sat.clauses.length, d = sat.res.deep, id = d.outputs[m], n = sat.varNames.length;
  const box = $('sat-models'), so = sat.res.outputs[m];
  if (id === null || id === undefined) { box.innerHTML = '<div class="dim">sat not learned — no models to read off</div>'; $('sat-model-count').textContent = ''; return; }
  const nd = satNode(id), rows = [];
  for (let r = 0; r < (1 << n); r++) if (hexBit(nd.bits, r)) rows.push(r);
  const proven = so.verified;
  $('sat-model-count').textContent = `(${rows.length} of ${1 << n}${proven ? ', exact' : ', not proven'})`;
  $('sat-f-check').textContent = proven
    ? (rows.length ? `sat is exact on all ${1 << n} assignments → the formula has exactly ${rows.length} model${rows.length > 1 ? 's' : ''}`
      : `sat is exact on all ${1 << n} assignments and never 1 → the formula is unsatisfiable`)
    : 'sat is not exact yet — its models are not trustworthy';
  if (!rows.length) { box.innerHTML = `<div class="sat-unsat">${proven ? 'unsatisfiable (proved)' : 'no models found'}</div>`; return; }
  box.innerHTML = rows.slice(0, 12).map(r => `<button type="button" data-r="${r}">${sat.varNames.map((v, i) => ((r >> (n - 1 - i)) & 1)).join('')}</button>`).join('') +
    (rows.length > 12 ? `<span class="dim">+${rows.length - 12} more</span>` : '');
  box.querySelectorAll('button').forEach(b => b.onclick = () => { const r = +b.dataset.r; satSetX((_, i) => (r >> (n - 1 - i)) & 1); });
}

function satBuildVars() {
  const el = $('sat-vars-list'); el.innerHTML = '';
  sat.varNames.forEach((nm, i) => {
    const d = document.createElement('div');
    d.className = 'inp'; d.id = 'sv-' + i;
    d.innerHTML = `<b>${esc(nm)}</b><span>0</span>`;
    d.onclick = () => { sat.x[i] ^= 1; satRefresh(); };
    el.appendChild(d);
  });
}

function satSetX(fn) { sat.x = sat.x.map((v, i) => fn(v, i) ? 1 : 0); satRefresh(); }

function satRow() { const n = sat.x.length; return sat.x.reduce((r, v, i) => r | (v << (n - 1 - i)), 0); }
function satNode(id) {
  if (!sat.live) return null;
  if (!sat._byId) { sat._byId = {}; sat.live.nodes.forEach(nd => sat._byId[nd.id] = nd); }
  return sat._byId[id];
}
function satOut(j) {    // learned value of output j (clause or sat) on the current assignment; null = not learned
  const id = sat.live && sat.live.outputs[j];
  if (id === null || id === undefined) return null;
  const nd = satNode(id); return nd ? hexBit(nd.bits, satRow()) : null;
}

function satRefresh() {
  sat.x.forEach((v, i) => { const d = $('sv-' + i); if (!d) return; d.classList.toggle('on', !!v); d.querySelector('span').textContent = v; });
  const m = sat.clauses.length;
  const lit = l => l > 0 ? sat.x[l - 1] : 1 - sat.x[-l - 1];
  const truth = sat.clauses.map(c => c.some(l => lit(l)) ? 1 : 0);
  const learned = sat.clauses.map((_, j) => satOut(j));
  const s = satOut(m);
  const ev = $('sat-eval'), badge = $('sat-ebadge');
  if (s === null) { ev.textContent = sat.live ? 'sat = ?' : '—'; badge.className = 'badge'; badge.textContent = sat.live ? 'sat not learned yet' : 'not learned yet'; }
  else {
    ev.textContent = `sat = ${s}`;
    badge.className = 'badge' + (s ? ' on' : '');
    const unsat = learned.filter(v => v === 0).length;
    badge.textContent = s ? 'this assignment is a model' : `${unsat} clause${unsat === 1 ? '' : 's'} false here`;
  }
  $('sat-clause-count').textContent = `(${truth.filter(Boolean).length}/${m} true here)`;
  const box = $('sat-clauses-box'); box.innerHTML = '';
  sat.clauses.forEach((c, j) => {
    const L = learned[j], out = sat.res && sat.res.outputs[j];
    const item = document.createElement('div');
    item.className = 'clause-item ' + (truth[j] ? 'sat' : 'unsat');
    const tag = L === null ? '…' : (out && !out.verified ? 'not exact' : (L === truth[j] ? `= ${L}` : `≠ ${truth[j]}`));
    item.innerHTML = `<span class="c-expr">C${j + 1}: ${esc(satClauseText(c))}</span><span class="c-badge">${tag}</span>`;
    if (out && out.definition) item.title = out.definition;
    box.appendChild(item);
  });
  satDrawCanvas(); satDrawCurve();
}

/* ── learned factor graph ─────────────────────────────────────────────── */
function satDrawCanvas() {
  const canvas = $('sat-canvas');
  if (!canvas || !canvas.parentElement.clientWidth) return;
  const box = canvas.parentElement, dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth, H = 370;
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr); x.clearRect(0, 0, W, H);
  const n = sat.varNames.length, m = sat.clauses.length;
  if (!n) return;
  const L = sat.live, now = performance.now();
  const xV = 44, xC = Math.round(W * .52), xS = W - 130, rV = Math.max(9, Math.min(15, (H - 40) / n / 2 - 4));
  const vY = i => 24 + (i + .5) * (H - 40) / n;
  const cY = j => 22 + (j + .5) * (H - 36) / m;
  const ch = Math.max(10, Math.min(24, (H - 36) / m - 5)), cw = 54;

  /* which inputs (and clause outputs) feed a learned node */
  const outOf = {};
  if (L) L.outputs.forEach((id, j) => { if (id !== null && id !== undefined) outOf[id] = j; });
  const support = id => {          // inputs reached through hidden signals, stopping at clause outputs
    const ins = new Set(), cls = new Set(), seen = new Set(), stack = [id];
    let first = true;
    while (stack.length) {
      const k = stack.pop(); if (seen.has(k)) continue; seen.add(k);
      if (!first && k in outOf && outOf[k] < m) { cls.add(outOf[k]); continue; }
      first = false;
      const nd = satNode(k); if (!nd) continue;
      nd.ins.forEach(s => 'input' in s ? ins.add(s.input) : stack.push(s.node));
    }
    return { ins: [...ins], cls: [...cls] };
  };
  const curve = (x0, y0, x1, y1) => { x.beginPath(); x.moveTo(x0, y0); const dx = x1 - x0; x.bezierCurveTo(x0 + dx * .5, y0, x1 - dx * .5, y1, x1, y1); };
  /* a clause that uses another clause: an arc on the right of the clause column */
  const loop = (y0, y1, c) => {
    const bow = 18 + Math.min(60, Math.abs(y1 - y0) * .25) + (c % 3) * 4;
    x.beginPath(); x.moveTo(xC + cw, y0); x.bezierCurveTo(xC + cw + bow, y0, xC + cw + bow, y1, xC + cw, y1);
  };
  const flick = k => .06 + .62 * Math.pow(Math.abs(Math.sin(now / 260 * (1 + (k % 5) * .23) + k * 1.91)), 3);

  /* wires into each clause neuron */
  for (let j = 0; j <= m; j++) {
    const ty = j < m ? cY(j) : H / 2, tx = j < m ? xC : xS;
    const id = L && L.outputs[j];
    if (id !== null && id !== undefined) {
      const sp = support(id), on = satOut(j) === 1;
      sp.ins.forEach(i => { curve(xV + rV, vY(i), tx, ty); x.strokeStyle = sat.x[i] ? 'rgba(255,255,255,.75)' : 'rgba(255,255,255,.18)'; x.lineWidth = 1.3; x.stroke(); });
      sp.cls.forEach(c => {
        if (j < m) loop(cY(c), ty, c); else curve(xC + cw, cY(c), tx, ty);
        x.strokeStyle = satOut(c) ? 'rgba(255,255,255,.75)' : 'rgba(255,255,255,.18)'; x.lineWidth = 1.3; x.stroke();
      });
      void on;
    } else if (L && L.phase === 'try' && L.out === j && !sat.res) {
      L.tries.forEach((s, k) => {
        x.save(); x.globalAlpha = flick(k);
        if ('input' in s) curve(xV + rV, vY(s.input), tx, ty);
        else if (s.node in outOf && outOf[s.node] < m) { if (j < m) loop(cY(outOf[s.node]), ty, outOf[s.node]); else curve(xC + cw, cY(outOf[s.node]), tx, ty); }
        else { x.restore(); return; }
        x.strokeStyle = '#fff'; x.lineWidth = 1.3; x.stroke(); x.restore();
      });
    }
  }

  /* variables */
  sat.varNames.forEach((nm, i) => {
    const on = !!sat.x[i], y = vY(i);
    x.beginPath(); x.arc(xV, y, rV, 0, Math.PI * 2);
    if (on) { x.fillStyle = '#fff'; x.fill(); } else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.4; x.stroke(); }
    x.font = (rV >= 13 ? '600 10px ' : '600 8.5px ') + 'JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = on ? '#2e3f9e' : 'rgba(255,255,255,.85)';
    x.fillText(truncate(x, nm, rV * 2 - 4), xV, y + .5);
  });

  /* clause neurons and the sat neuron */
  const neuron = (j, left, y, w, h) => {
    const id = L && L.outputs[j], name = j < m ? 'C' + (j + 1) : 'sat';
    const trying = L && L.phase === 'try' && L.out === j && !sat.res;
    x.beginPath(); x.roundRect(left, y - h / 2, w, h, Math.min(8, h / 2));
    if (id === null || id === undefined) {
      x.save(); x.setLineDash([3, 3]); if (trying) x.lineDashOffset = -now / 40;
      x.strokeStyle = trying ? `rgba(255,255,255,${.55 + .35 * Math.sin(now / 180)})` : 'rgba(255,255,255,.3)';
      x.lineWidth = 1.3; x.stroke(); x.restore();
      x.fillStyle = 'rgba(255,255,255,.7)';
      x.font = '600 9px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
      x.fillText(trying ? name + ' ?' : name, left + w / 2, y + .5);
      return;
    }
    const nd = satNode(id), v = satOut(j);
    const out = sat.res && sat.res.outputs[j];
    x.fillStyle = v ? '#fff' : 'rgba(255,255,255,.26)'; x.fill();
    if (out && !out.verified) { x.strokeStyle = '#ffd0d0'; x.lineWidth = 1.5; x.stroke(); }
    const SATSYM = { THRESHOLD: '≥', XOR: '⊕', 'DECISION LIST': 'if', AND: '∧' };
    const constant = nd && nd.ins.length === 0;   // fitted as a constant (e.g. sat ≡ 0)
    const sym = !nd ? '' : constant ? `≡ ${hexBit(nd.bits, 0)}` : nd.sym === 'COUNT' ? nd.label : (SATSYM[nd.sym] || nd.label);
    x.fillStyle = v ? '#2e3f9e' : '#fff';
    x.font = `600 ${h >= 18 ? 9.5 : 8}px JetBrains Mono`; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillText(`${name} ${sym}`, left + w / 2, y + .5);
  };
  sat.clauses.forEach((_, j) => neuron(j, xC, cY(j), cw, ch));
  const sh = Math.min(H - 60, Math.max(46, m * 6));
  neuron(m, xS, H / 2, 58, sh);

  /* output */
  const sv = satOut(m), xo = W - 34;
  x.beginPath(); x.moveTo(xS + 58, H / 2); x.lineTo(xo - 16, H / 2);
  x.strokeStyle = sv ? 'rgba(255,255,255,.85)' : 'rgba(255,255,255,.18)'; x.lineWidth = 1.4; x.stroke();
  x.beginPath(); x.arc(xo, H / 2, 16, 0, Math.PI * 2);
  if (sv) { x.fillStyle = '#fff'; x.fill(); } else { x.strokeStyle = 'rgba(255,255,255,.55)'; x.lineWidth = 1.6; x.stroke(); }
  x.font = '700 13px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
  x.fillStyle = sv ? '#2e3f9e' : 'rgba(255,255,255,.85)';
  x.fillText(sv === null ? '?' : String(sv), xo, H / 2 + .5);
  x.font = '600 9.5px JetBrains Mono'; x.fillStyle = 'rgba(255,255,255,.7)';
  x.fillText('sat', xo, H / 2 + 29);
  if (!L) { x.fillStyle = 'rgba(255,255,255,.6)'; x.font = '600 10px JetBrains Mono'; x.fillText('press "learn the formula"', W / 2, 14); }
}

function satDrawCurve() {
  const canvas = $('sat-curve');
  if (!canvas || !canvas.parentElement.clientWidth) return;
  const dpr = window.devicePixelRatio || 1, W = canvas.parentElement.clientWidth - 36, H = 120;
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.width = W + 'px'; canvas.style.height = H + 'px';
  const x = canvas.getContext('2d'); x.scale(dpr, dpr); x.clearRect(0, 0, W, H);
  x.strokeStyle = 'rgba(255,255,255,.25)'; x.beginPath(); x.moveTo(0, H - 15.5); x.lineTo(W, H - 15.5); x.stroke();
  const h = sat.hist;
  if (!h || !h.solved.length) return;
  const S = [0, ...h.solved], R = [h.rows[0], ...h.rows], k = S.length, maxR = Math.max(...R, 1);
  const X = i => 4 + i / Math.max(k - 1, 1) * (W - 8);
  const line = (vals, ys, a, dash) => {
    x.save(); x.globalAlpha = a; x.strokeStyle = '#fff'; x.lineWidth = 1.6; x.setLineDash(dash); x.beginPath();
    vals.forEach((v, i) => i ? x.lineTo(X(i), ys(v)) : x.moveTo(X(i), ys(v))); x.stroke(); x.restore();
  };
  line(R, v => H - 16 - v / maxR * (H - 30), .45, [5, 4]);
  line(S, v => H - 16 - v / 100 * (H - 30), .95, []);
  x.font = '9px JetBrains Mono'; x.fillStyle = 'rgba(255,255,255,.8)'; x.textAlign = 'left';
  x.fillText('learned 0→100%', 4, 10);
  x.fillStyle = 'rgba(255,255,255,.5)'; x.fillText(`assignments seen ${R[0]}→${maxR}`, 140, 10);
  x.textAlign = 'right'; x.fillText(`step ${h.solved.length}`, W - 4, H - 4);
}

/* ── CNF Text Parsing & Generation Helpers ───────────────────────────── */
function parseCNFText(text) {
  let clean = text.trim();
  if (!clean) throw new Error('Formula cannot be empty');

  let clauseStrings = clean.split(/&|\band\b|\n/i).map(s => s.trim()).filter(Boolean);
  if (clauseStrings.length === 1 && clean.includes(')(')) {
    clauseStrings = clean.split(/\)\s*\(/).map(s => s.replace(/[()]/g, '').trim());
  }

  const varMap = new Map();
  const clauses = [];

  for (let cStr of clauseStrings) {
    let unparenthesized = cStr.replace(/[()]/g, '').trim();
    if (!unparenthesized) continue;
    const litStrings = unparenthesized.split(/\||\bor\b|\s+/i).map(s => s.trim()).filter(Boolean);
    const clause = [];
    for (let rawLit of litStrings) {
      let isNeg = false;
      let lit = rawLit;
      if (lit.startsWith('~') || lit.startsWith('!') || lit.startsWith('-')) {
        isNeg = true;
        lit = lit.slice(1).trim();
      } else if (lit.toLowerCase().startsWith('not ')) {
        isNeg = true;
        lit = lit.slice(4).trim();
      }
      if (!lit) continue;
      let varIdx = varMap.get(lit);
      if (!varIdx) {
        varIdx = varMap.size + 1;
        varMap.set(lit, varIdx);
      }
      clause.push(isNeg ? -varIdx : varIdx);
    }
    if (clause.length > 0) clauses.push(clause);
  }

  if (clauses.length === 0) throw new Error('No valid clauses parsed.');
  const nVars = varMap.size;
  const varNames = new Array(nVars);
  for (let [name, idx] of varMap.entries()) {
    varNames[idx - 1] = name;
  }
  return { clauses, nVars, varNames };
}

function generateRandom3Sat(nVars = 4, nClauses = 8) {
  const clauses = [];
  for (let i = 0; i < nClauses; i++) {
    const vars = [];
    while (vars.length < Math.min(3, nVars)) {
      const v = Math.floor(Math.random() * nVars) + 1;
      if (!vars.includes(v)) vars.push(v);
    }
    const clause = vars.map(v => Math.random() > 0.5 ? v : -v);
    clauses.push(clause);
  }
  const varNames = Array.from({ length: nVars }, (_, i) => `x${i + 1}`);
  return { clauses, nVars, varNames };
}
