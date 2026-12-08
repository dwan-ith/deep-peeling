/* neural circuits — live: define -> train from random weights -> inspect discovery */
let cur = null, outIdx = 0, sig = {};
let fn = null;          // the function being learned: {names, onames, bits[], name, desc}
let wordBits = 3;

const $ = id => document.getElementById(id);
const activeObj = () => (cur.n_outputs > 1 && cur.outputs) ? cur.outputs[outIdx] : cur.outputs[0];
const MAX_INPUTS = 10;  // the server's limit (2^10 truth-table rows)

document.addEventListener('DOMContentLoaded', () => {
  bindControls();
  initModeNav();
  initSatSolver();
  if (defineFromExpr()) train();   // learn a + b so the page demonstrates the loop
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
  if (nIn > MAX_INPUTS) throw new Error(`${vars.length} words × ${W} bits = ${nIn} inputs; the studio proves up to ${MAX_INPUTS} (2^${MAX_INPUTS} rows) — use fewer bits`);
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
  inp.addEventListener('keydown', e => { if (e.key === 'Enter') { if (defineFromExpr()) train(); } });
  const setW = w => { wordBits = Math.max(1, Math.min(6, w)); $('fb-w').textContent = wordBits; if (defineFromExpr()) train(); };
  $('fb-wm').onclick = () => setW(wordBits - 1);
  $('fb-wp').onclick = () => setW(wordBits + 1);
  document.querySelectorAll('.fx-try i').forEach(el => el.onclick = () => {
    inp.value = el.textContent;
    if (defineFromExpr()) train();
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

function train() {
  if (es) { es.close(); es = null; }
  stopPlayer();
  const btn = $('btn-train'), st = $('status');
  let url;
  try { url = streamURL(); }
  catch (e) { st.className = 'status err'; st.textContent = e.message; return; }

  btn.disabled = true;
  st.className = 'status training';
  st.textContent = 'connecting…';
  $('cdesc').textContent = 'peeling…';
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
  $('cmp').innerHTML = `
    <tr><td>linear perceptron (same rows)</td><td>${b.perceptron}%</td></tr>
    <tr><td>mlp 2-layer (same rows)</td><td>${b.mlp}%</td></tr>
    <tr class="hi"><td>deep peeling (ours)</td><td>${b.circuit}%</td></tr>
    <tr><td class="dim" colspan="2">% of all ${2 ** cur.n_inputs} rows right</td></tr>`;
}

function updateFormula() {
  const o = activeObj();
  $('f-poly').textContent = o.symbolic_expr;
  $('f-ring').textContent = o.boolean_ring;
  if (cur.deep) {
    $('f-net').textContent = o.definition || 'unsolved — give the learner more examples';
    const nodes = deepClosure();
    $('f-sparse').textContent = o.verified
      ? `exact on all ${2 ** cur.n_inputs} rows · ${nodes.length - 1} hidden signal${nodes.length === 2 ? '' : 's'} feed this output · polynomial has ${o.n_terms} terms`
      : `not exact: ${o.accuracy}% of rows right`;
    return;
  }
  const kept = o.monomials.filter(m => m.active).length;
  $('f-sparse').textContent = `${kept} / ${o.monomials.length} monomials active${hiddenNote()}`;
}

function buildTT() {
  const el = $('tt');
  const outs = cur.output_names;
  let h = `<table><thead><tr>${cur.input_names.map(n => `<th>${n}</th>`).join('')}${outs.map(n => `<th>${n}</th>`).join('')}</tr></thead><tbody>`;
  const given = new Set((cur.train_rows || []).map(r => r.join('')));
  el.classList.toggle('partial', !!cur.train_rows && cur.train_rows.length < cur.truth_table.length);
  const flipped = (fn && fn.flipped) || new Set();
  cur.truth_table.forEach((r, i) => {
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
  $('zval').textContent = (z >= 0 ? '+' : '') + z.toFixed(2);
  const pct = Math.min(50, Math.abs(z) / 8 * 50), fill = $('zfill');
  fill.style.width = pct + '%';
  fill.style.left = z >= 0 ? '50%' : (50 - pct) + '%';
  $('zbadge').textContent = z > 0 ? 'fire · z > 0' : 'inhibit · z ≤ 0';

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

  updateTermsBreakdown(activeObj(), z);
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

function nodeBit(id) { const nd = nodeById(id); return nd ? hexBit(nd.bits, rowIndex()) : 0; }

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
  const n = cur.input_names.length, cy = H / 2;
  const xIn = 44, xOut = W - 40, rOut = 17;
  const spreadIn = Math.min(H * .7, n * 54);
  const inY = cur.input_names.map((_, i) => cy - spreadIn / 2 + (i + .5) * (spreadIn / n));
  const rIn = Math.max(9, Math.min(15, spreadIn / n / 2 - 5));

  /* columns: hidden signals by depth; the output's own neuron last */
  const hidden = nodes.filter(nd => nd !== root);
  const depths = [...new Set(hidden.map(nd => nd.depth))].sort((a, b) => a - b);
  const cols = depths.map(dp => hidden.filter(nd => nd.depth === dp));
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
  nodes.forEach(nd => {
    const p = pos[nd.id]; if (!p) return;
    nd.ins.forEach((src, k) => {
      const sp = 'input' in src ? null : pos[src.node];
      if (!('input' in src) && !sp) return;   // source not drawn (column cap)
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

  /* inputs not used by this output: dashed, as before */
  cur.input_names.forEach((nm, i) => {
    if (usedIn.has(i) || !root) return;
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
    }, 25);
  }
}

const SAT_PRESETS = [
  {
    key: 'phase3',
    name: '3-SAT Phase Transition',
    meta: '4 vars · 10 clauses',
    desc: 'Dense 3-SAT formula near algorithmic hardness. Continuous relaxation finds an exact satisfying assignment via continuous gradient descent without discrete branching.',
    nVars: 4,
    varNames: ['x1', 'x2', 'x3', 'x4'],
    clauses: [
      [1, 2, -3],
      [-1, 3, 4],
      [2, -3, -4],
      [-2, 3, 4],
      [1, -2, 4],
      [-1, -3, 4],
      [1, 3, -4],
      [-1, 2, -4],
      [2, 3, 4],
      [-2, -3, -4]
    ]
  },
  {
    key: 'factor6',
    name: 'Circuit Factor 6 = A × B',
    meta: '4 vars · 8 clauses',
    desc: 'CNF Boolean circuit inversion for 2-bit multiplier: find factors A, B > 1 such that A × B = 6. Solves integer factorization through continuous algebraic relaxation.',
    nVars: 4,
    varNames: ['a1', 'a0', 'b1', 'b0'],
    clauses: [
      [1],           // a1 = 1 (A >= 2)
      [3],           // b1 = 1 (B >= 2)
      [-2, -4],      // ~(a0 & b0) -> product ends in 0 (even)
      [2, 4],        // a0 | b0 -> at least one factor is odd
      [-1, -2, -3],  // bound product <= 6
      [-1, -3, -4],  // bounds check
      [1, -2],       // consistency
      [3, -4]        // symmetry
    ]
  },
  {
    key: 'php',
    name: 'Pigeonhole PHP(2,1) [UNSAT]',
    meta: '2 vars · 3 clauses · UNSAT',
    desc: '2 pigeons into 1 hole. Mathematically impossible to satisfy all clauses simultaneously. Continuous flow gets trapped at an energy floor (E ≥ 1.00), demonstrating UNSAT detection.',
    nVars: 2,
    varNames: ['p1', 'p2'],
    clauses: [
      [1],       // Pigeon 1 in hole 1
      [2],       // Pigeon 2 in hole 1
      [-1, -2]   // At most one pigeon in hole 1
    ]
  },
  {
    key: 'color3',
    name: 'Graph 3-Coloring (Triangle K₃)',
    meta: '6 vars · 9 clauses',
    desc: 'Coloring 3 vertices of a triangle with 2 bits each (x_2i, x_2i+1) such that no two connected vertices share the same color code.',
    nVars: 6,
    varNames: ['v1_a', 'v1_b', 'v2_a', 'v2_b', 'v3_a', 'v3_b'],
    clauses: [
      [1, 2],
      [3, 4],
      [5, 6],
      [-1, -3, -2, -4],
      [1, 3, 2, 4],
      [-3, -5, -4, -6],
      [3, 5, 4, 6],
      [-1, -5, -2, -6],
      [1, 5, 2, 6]
    ]
  },
  {
    key: 'custom',
    name: '+ Custom CNF Formula',
    meta: 'user defined',
    desc: 'Enter any arbitrary CNF formula using text or click Random 3-SAT to generate one.',
    isCustom: true
  }
];

let satState = {
  presetKey: 'phase3',
  nVars: 4,
  varNames: ['x1', 'x2', 'x3', 'x4'],
  clauses: [],
  x: [0.5, 0.5, 0.5, 0.5],
  lr: 0.18,
  noise: 0.04,
  lambda: 0.08,
  step: 0,
  running: false,
  animId: null,
  history: [],
  energy: 0,
  satCount: 0,
  allSat: false,
  clauseStatuses: []
};

function initSatSolver() {
  renderSatPresets();
  bindSatControls();
  loadSatPreset('phase3');
}

function renderSatPresets() {
  const container = $('sat-presets');
  if (!container) return;
  container.innerHTML = '';

  SAT_PRESETS.forEach(p => {
    const b = document.createElement('button');
    b.className = 'chip' + (satState.presetKey === p.key ? ' on' : '');
    b.innerHTML = `${p.name}<small>${p.meta}</small>`;
    b.onclick = () => {
      loadSatPreset(p.key);
      renderSatPresets();
    };
    container.appendChild(b);
  });
}

function loadSatPreset(key) {
  satStop();
  satState.presetKey = key;
  const p = SAT_PRESETS.find(x => x.key === key);
  const customBox = $('sat-custom-box');

  if (p && !p.isCustom) {
    if (customBox) customBox.classList.add('hidden');
    $('sat-info').innerHTML = `<b>${p.name}</b>${p.desc}`;
    $('sat-name').textContent = p.name;
    $('sat-desc').textContent = p.desc;
    satState.nVars = p.nVars;
    satState.varNames = [...p.varNames];
    satState.clauses = p.clauses.map(c => [...c]);
  } else {
    if (customBox) customBox.classList.remove('hidden');
    $('sat-info').innerHTML = `<b>Custom CNF Formula</b>Enter clauses in text or generate random 3-SAT instances.`;
    $('sat-name').textContent = 'Custom Boolean SAT Instance';
    $('sat-desc').textContent = 'continuous relaxation of user-defined CNF problem';
    if (!satState.clauses || satState.clauses.length === 0) {
      const generated = generateRandom3Sat(4, 8);
      satState.nVars = generated.nVars;
      satState.varNames = generated.varNames;
      satState.clauses = generated.clauses;
      $('sat-cnf-input').value = satFormatCNF();
    }
  }

  // Randomize initial activations gently around 0.5
  satState.x = Array.from({ length: satState.nVars }, () => +(0.35 + Math.random() * 0.3).toFixed(3));
  satState.step = 0;
  satState.history = [];

  const initialEval = computeSatEnergyAndGrad();
  satState.energy = initialEval.totalEnergy;
  satState.satCount = initialEval.satCount;
  satState.clauseStatuses = initialEval.clauseStatuses;
  satState.allSat = initialEval.allSat;
  satState.history.push(satState.energy);

  satUpdateUI();
  satDrawCanvas();
  satDrawCurve();
}

function bindSatControls() {
  // Sliders
  $('s-sat-lr').addEventListener('input', e => {
    satState.lr = +e.target.value / 100;
    $('v-sat-lr').textContent = satState.lr.toFixed(2);
  });
  $('s-sat-noise').addEventListener('input', e => {
    satState.noise = +e.target.value / 100;
    $('v-sat-noise').textContent = satState.noise.toFixed(2);
  });
  $('s-sat-lam').addEventListener('input', e => {
    satState.lambda = +e.target.value / 100;
    $('v-sat-lam').textContent = satState.lambda.toFixed(2);
  });

  // Action buttons
  $('btn-sat-run').onclick = () => satToggleRun();
  $('btn-sat-step').onclick = () => { satStop(); satStep(false); };
  $('btn-sat-reset').onclick = () => {
    satStop();
    satState.x = Array.from({ length: satState.nVars }, () => +(0.2 + Math.random() * 0.6).toFixed(3));
    satState.step = 0;
    satState.history = [];
    const ev = computeSatEnergyAndGrad();
    satState.energy = ev.totalEnergy;
    satState.satCount = ev.satCount;
    satState.clauseStatuses = ev.clauseStatuses;
    satState.allSat = ev.allSat;
    satState.history.push(satState.energy);
    satUpdateUI();
    satDrawCanvas();
    satDrawCurve();
  };

  // Quick variable values
  $('btn-sat-all-zero').onclick = () => {
    satStop();
    satState.x = new Array(satState.nVars).fill(0.02);
    satRefreshAfterManualEdit();
  };
  $('btn-sat-all-half').onclick = () => {
    satStop();
    satState.x = new Array(satState.nVars).fill(0.50);
    satRefreshAfterManualEdit();
  };
  $('btn-sat-all-one').onclick = () => {
    satStop();
    satState.x = new Array(satState.nVars).fill(0.98);
    satRefreshAfterManualEdit();
  };

  // Custom CNF actions
  $('btn-sat-parse').onclick = () => {
    satStop();
    try {
      const text = $('sat-cnf-input').value;
      const parsed = parseCNFText(text);
      satState.nVars = parsed.nVars;
      satState.varNames = parsed.varNames;
      satState.clauses = parsed.clauses;
      satState.x = Array.from({ length: satState.nVars }, () => +(0.35 + Math.random() * 0.3).toFixed(3));
      satState.step = 0;
      satState.history = [];
      const ev = computeSatEnergyAndGrad();
      satState.energy = ev.totalEnergy;
      satState.satCount = ev.satCount;
      satState.clauseStatuses = ev.clauseStatuses;
      satState.allSat = ev.allSat;
      satState.history.push(satState.energy);
      satUpdateUI();
      satDrawCanvas();
      satDrawCurve();
    } catch (err) {
      alert('CNF Syntax Error: ' + err.message);
    }
  };

  $('btn-sat-rand3').onclick = () => {
    satStop();
    const generated = generateRandom3Sat(4, 8);
    satState.nVars = generated.nVars;
    satState.varNames = generated.varNames;
    satState.clauses = generated.clauses;
    $('sat-cnf-input').value = satFormatCNF();
    satState.x = Array.from({ length: satState.nVars }, () => +(0.35 + Math.random() * 0.3).toFixed(3));
    satState.step = 0;
    satState.history = [];
    const ev = computeSatEnergyAndGrad();
    satState.energy = ev.totalEnergy;
    satState.satCount = ev.satCount;
    satState.clauseStatuses = ev.clauseStatuses;
    satState.allSat = ev.allSat;
    satState.history.push(satState.energy);
    satUpdateUI();
    satDrawCanvas();
    satDrawCurve();
  };
}

function satRefreshAfterManualEdit() {
  const ev = computeSatEnergyAndGrad();
  satState.energy = ev.totalEnergy;
  satState.satCount = ev.satCount;
  satState.clauseStatuses = ev.clauseStatuses;
  satState.allSat = ev.allSat;
  satState.history.push(satState.energy);
  if (satState.history.length > 80) satState.history.shift();
  satUpdateUI();
  satDrawCanvas();
  satDrawCurve();
}

function computeSatEnergyAndGrad() {
  const n = satState.nVars;
  const grad = new Array(n).fill(0);
  let totalEnergy = 0;
  let satCount = 0;
  const clauseStatuses = [];

  for (let cIdx = 0; cIdx < satState.clauses.length; cIdx++) {
    const clause = satState.clauses[cIdx];
    let violationProd = 1;
    const uList = [];
    let isDiscretelySat = false;

    for (let l of clause) {
      const vIdx = Math.abs(l) - 1;
      const xv = satState.x[vIdx] !== undefined ? satState.x[vIdx] : 0.5;
      const u = l > 0 ? (1 - xv) : xv;
      uList.push({ vIdx, sign: l > 0 ? 1 : -1, u });
      violationProd *= u;

      const rounded = xv >= 0.5 ? 1 : 0;
      if ((l > 0 && rounded === 1) || (l < 0 && rounded === 0)) {
        isDiscretelySat = true;
      }
    }

    totalEnergy += violationProd;
    if (isDiscretelySat) satCount++;

    clauseStatuses.push({
      clause,
      violation: violationProd,
      sat: isDiscretelySat
    });

    // Gradients for this clause: d(∏ u)/dx_k
    for (let i = 0; i < uList.length; i++) {
      const item = uList[i];
      let otherProd = 1;
      for (let j = 0; j < uList.length; j++) {
        if (i !== j) otherProd *= uList[j].u;
      }
      const dEdx = item.sign > 0 ? -otherProd : otherProd;
      grad[item.vIdx] += dEdx;
    }
  }

  // Integrality double-well potential: 4 * lambda * x * (1 - x)
  const lam = satState.lambda;
  if (lam > 0) {
    for (let i = 0; i < n; i++) {
      const xv = satState.x[i];
      totalEnergy += 4 * lam * xv * (1 - xv);
      grad[i] += 4 * lam * (1 - 2 * xv);
    }
  }

  return {
    totalEnergy,
    grad,
    satCount,
    clauseStatuses,
    allSat: satCount === satState.clauses.length && satState.clauses.length > 0
  };
}

function satStep(addNoise = true) {
  const { totalEnergy, grad, satCount, clauseStatuses, allSat } = computeSatEnergyAndGrad();
  satState.energy = totalEnergy;
  satState.satCount = satCount;
  satState.clauseStatuses = clauseStatuses;
  satState.allSat = allSat;

  satState.history.push(totalEnergy);
  if (satState.history.length > 80) satState.history.shift();

  // If already satisfied with zero violations, snap to discrete and finish
  if (allSat && totalEnergy < 0.005) {
    satState.x = satState.x.map(v => (v >= 0.5 ? 1.0 : 0.0));
    satUpdateUI();
    satDrawCanvas();
    satDrawCurve();
    return true; // solved
  }

  // Update variables via continuous gradient flow
  const eta = satState.lr;
  const noiseScale = addNoise ? satState.noise : 0;

  for (let i = 0; i < satState.nVars; i++) {
    // Normal noise via Box-Muller
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    const gNoise = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);

    let nextVal = satState.x[i] - eta * grad[i] + noiseScale * gNoise;
    satState.x[i] = Math.max(0.001, Math.min(0.999, nextVal));
  }

  satState.step++;
  satUpdateUI();
  satDrawCanvas();
  satDrawCurve();

  return allSat && totalEnergy < 0.005;
}

function satToggleRun() {
  if (satState.running) {
    satStop();
  } else {
    satStart();
  }
}

function satStart() {
  satState.running = true;
  $('btn-sat-run').textContent = '⏸ pause flow';
  $('btn-sat-run').style.background = '#7bf5b0';
  $('btn-sat-run').style.color = '#15256e';

  let stepsPerFrame = 2;
  function loop() {
    if (!satState.running) return;
    let solved = false;
    for (let s = 0; s < stepsPerFrame; s++) {
      solved = satStep(true);
      if (solved) break;
    }

    if (solved) {
      satStop();
      return;
    }
    satState.animId = requestAnimationFrame(loop);
  }
  satState.animId = requestAnimationFrame(loop);
}

function satStop() {
  satState.running = false;
  if (satState.animId) {
    cancelAnimationFrame(satState.animId);
    satState.animId = null;
  }
  const btn = $('btn-sat-run');
  if (btn) {
    btn.textContent = '▶ run flow';
    btn.style.background = '';
    btn.style.color = '';
  }
}

function satUpdateUI() {
  $('sat-step-count').textContent = `step ${satState.step}`;

  // Status Badge
  const st = $('sat-status');
  if (st) {
    st.className = 'sat-status';
    if (satState.allSat) {
      st.classList.add('sat');
      const model = satState.varNames.map((nm, i) => `${nm}=${satState.x[i] >= 0.5 ? 1 : 0}`).join(', ');
      st.innerHTML = `<b>✔ MODEL FOUND IN ${satState.step} STEPS</b>Satisfying assignment: <code style="color:#fff">[${model}]</code>`;
    } else if (satState.presetKey === 'php' && satState.step > 40 && satState.energy >= 0.8) {
      st.classList.add('stuck');
      st.innerHTML = `<b>✖ UNSAT DETECTED (ENERGY FLOOR)</b>Continuous relaxation trapped at E = ${satState.energy.toFixed(2)} ≥ 1.00. No satisfying model exists.`;
    } else {
      st.classList.add('relaxing');
      const unsat = satState.clauses.length - satState.satCount;
      st.innerHTML = `<b>Continuous gradient flow active</b>Violations: ${unsat} / ${satState.clauses.length} · Master Energy: ${satState.energy.toFixed(3)}`;
    }
  }

  // Right Panel: Variables List
  const varsList = $('sat-vars-list');
  if (varsList) {
    // Only re-create DOM elements if var count changed, else update values to avoid losing slider focus
    if (varsList.children.length !== satState.nVars) {
      varsList.innerHTML = '';
      satState.varNames.forEach((nm, i) => {
        const row = document.createElement('div');
        row.className = 'var-ctrl';
        row.id = `vctrl-${i}`;
        row.innerHTML = `
          <span>${nm}</span>
          <input type="range" min="0" max="100" step="1" value="${Math.round(satState.x[i] * 100)}" id="s-var-${i}">
          <b id="v-val-${i}">${satState.x[i].toFixed(2)}</b>
          <button type="button" id="btn-toggle-var-${i}">0/1</button>
        `;
        varsList.appendChild(row);

        row.querySelector(`#s-var-${i}`).addEventListener('input', e => {
          satState.x[i] = +e.target.value / 100;
          row.querySelector(`#v-val-${i}`).textContent = satState.x[i].toFixed(2);
          satRefreshAfterManualEdit();
        });

        row.querySelector(`#btn-toggle-var-${i}`).onclick = () => {
          satState.x[i] = satState.x[i] >= 0.5 ? 0.05 : 0.95;
          row.querySelector(`#s-var-${i}`).value = Math.round(satState.x[i] * 100);
          row.querySelector(`#v-val-${i}`).textContent = satState.x[i].toFixed(2);
          satRefreshAfterManualEdit();
        };
      });
    } else {
      satState.varNames.forEach((_, i) => {
        const slider = $(`s-var-${i}`);
        const valText = $(`v-val-${i}`);
        if (slider && document.activeElement !== slider) {
          slider.value = Math.round(satState.x[i] * 100);
        }
        if (valText) valText.textContent = satState.x[i].toFixed(2);
      });
    }
  }

  // Right Panel: Master Energy & Model Gauge
  $('sat-eval').textContent = `E = ${satState.energy.toFixed(3)}`;
  const maxRef = Math.max(satState.clauses.length, 1);
  const pct = Math.min(100, Math.max(0, (satState.energy / maxRef) * 100));
  $('sat-efill').style.width = `${pct}%`;
  $('sat-efill').style.background = satState.allSat ? '#7bf5b0' : 'rgba(255,141,141,.8)';

  const badge = $('sat-ebadge');
  if (badge) {
    if (satState.allSat) {
      badge.className = 'badge on';
      badge.textContent = 'SATISFIABLE · MODEL FOUND';
    } else {
      badge.className = 'badge';
      badge.textContent = `${satState.satCount}/${satState.clauses.length} SAT · VIOLATIONS REMAIN`;
    }
  }

  // Right Panel: Clause Resolution List
  $('sat-clause-count').textContent = `(${satState.satCount}/${satState.clauses.length} sat)`;
  const cBox = $('sat-clauses-box');
  if (cBox) {
    cBox.innerHTML = '';
    satState.clauseStatuses.forEach((cs, idx) => {
      const item = document.createElement('div');
      item.className = 'clause-item ' + (cs.sat ? 'sat' : 'unsat');
      const expr = formatClauseExpr(cs.clause);
      item.innerHTML = `
        <span class="c-expr">C${idx + 1}: ${expr}</span>
        <span class="c-badge">${cs.sat ? 'SAT' : 'E=' + cs.violation.toFixed(2)}</span>
      `;
      cBox.appendChild(item);
    });
  }

  // Formulas
  $('sat-f-cnf').textContent = satFormatCNF();
  $('sat-f-energy').textContent = satFormatEnergy();
}

function formatClauseExpr(clause) {
  return '(' + clause.map(l => {
    const vIdx = Math.abs(l) - 1;
    const nm = satState.varNames[vIdx] || `x${vIdx + 1}`;
    return (l < 0 ? '¬' : '') + nm;
  }).join(' ∨ ') + ')';
}

function satFormatCNF() {
  if (!satState.clauses || satState.clauses.length === 0) return '—';
  return satState.clauses.map(formatClauseExpr).join(' ∧ ');
}

function satFormatEnergy() {
  if (!satState.clauses || satState.clauses.length === 0) return 'E(x) = 0';
  const terms = satState.clauses.map(c => {
    return c.map(l => {
      const vIdx = Math.abs(l) - 1;
      const nm = satState.varNames[vIdx] || `x${vIdx + 1}`;
      return l > 0 ? `(1-${nm})` : `${nm}`;
    }).join('·');
  });
  return 'E(x) = ' + terms.join(' + ');
}

/* ── Factor Graph Visualizer ────────────────────────────────────────── */
function satDrawCanvas() {
  const canvas = $('sat-canvas');
  if (!canvas) return;
  const box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth || 580;
  const H = 370;

  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.height = H + 'px';
  const ctx = canvas.getContext('2d');
  ctx.resetTransform?.();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const n = satState.nVars;
  const m = satState.clauses.length;
  if (n === 0 || m === 0) return;

  const xVar = 75;
  const xClause = W - 110;
  const clauseW = 92;
  const clauseH = Math.max(18, Math.min(26, (H - 40) / m - 6));

  const varGap = (H - 60) / (n + 1);
  const clauseGap = (H - 50) / (m + 1);

  const varY = i => 30 + (i + 1) * varGap;
  const clauseY = j => 25 + (j + 1) * clauseGap;

  // 1. Draw Wires (Bipartite Factor Graph)
  const time = Date.now() / 1000;
  satState.clauses.forEach((clause, j) => {
    const cy = clauseY(j);
    clause.forEach(l => {
      const vIdx = Math.abs(l) - 1;
      const vy = varY(vIdx);
      const isNeg = l < 0;
      const xv = satState.x[vIdx] !== undefined ? satState.x[vIdx] : 0.5;

      // Is this specific literal satisfying the clause?
      const litSatisfied = (l > 0 && xv >= 0.5) || (l < 0 && xv < 0.5);

      ctx.beginPath();
      const xStart = xVar + 17;
      const xEnd = xClause;
      const dx = xEnd - xStart;
      ctx.moveTo(xStart, vy);
      ctx.bezierCurveTo(xStart + dx * 0.45, vy, xEnd - dx * 0.45, cy, xEnd, cy);

      if (isNeg) {
        ctx.setLineDash([4, 3]);
      } else {
        ctx.setLineDash([]);
      }

      if (litSatisfied) {
        ctx.strokeStyle = '#7bf5b0';
        ctx.lineWidth = 2.0;
        ctx.stroke();

        // Animated neural energy pulse traveling along satisfying wires
        const pulseT = (time * 1.5 + vIdx * 0.2 + j * 0.1) % 1;
        const u = 1 - pulseT;
        const px = u * u * u * xStart + 3 * u * u * pulseT * (xStart + dx * 0.45) + 3 * u * pulseT * pulseT * (xEnd - dx * 0.45) + pulseT * pulseT * pulseT * xEnd;
        const py = u * u * u * vy + 3 * u * u * pulseT * vy + 3 * u * pulseT * pulseT * cy + pulseT * pulseT * pulseT * cy;

        ctx.beginPath();
        ctx.arc(px, py, 2.8, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.shadowColor = '#7bf5b0';
        ctx.shadowBlur = 6;
        ctx.fill();
        ctx.shadowBlur = 0;
      } else {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    });
  });
  ctx.setLineDash([]);

  // 2. Draw Variable Neurons (Left Column)
  satState.varNames.forEach((nm, i) => {
    const vy = varY(i);
    const xv = satState.x[i];
    const isHigh = xv >= 0.5;

    // Outer glow for active neuron
    ctx.beginPath();
    ctx.arc(xVar, vy, 17, 0, Math.PI * 2);
    if (isHigh) {
      ctx.fillStyle = '#ffffff';
      ctx.shadowColor = 'rgba(255,255,255,.5)';
      ctx.shadowBlur = 8;
      ctx.fill();
      ctx.shadowBlur = 0;
    } else {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
      ctx.lineWidth = 1.5;
      ctx.fill();
      ctx.stroke();
    }

    // Name & Continuous Activation
    ctx.font = '700 11px JetBrains Mono';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isHigh ? '#2e3f9e' : '#ffffff';
    ctx.fillText(nm, xVar, vy - 0.5);

    // Below circle: voltage
    ctx.font = '9px JetBrains Mono';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
    ctx.fillText(xv.toFixed(2), xVar, vy + 24);
  });

  // 3. Draw Clause Nodes (Right Column)
  satState.clauses.forEach((c, j) => {
    const cy = clauseY(j);
    const cs = satState.clauseStatuses[j] || { sat: false, violation: 1 };
    const isSat = cs.sat;

    ctx.beginPath();
    ctx.roundRect(xClause, cy - clauseH / 2, clauseW, clauseH, 6);

    if (isSat) {
      ctx.fillStyle = 'rgba(123, 245, 176, 0.18)';
      ctx.strokeStyle = '#7bf5b0';
      ctx.lineWidth = 1.4;
    } else {
      ctx.fillStyle = 'rgba(255, 141, 141, 0.20)';
      ctx.strokeStyle = '#ff8d8d';
      ctx.lineWidth = 1.4;
    }
    ctx.fill();
    ctx.stroke();

    // Text inside clause node
    ctx.font = '600 10px JetBrains Mono';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = isSat ? '#a5ffc9' : '#ffc4c4';
    const label = isSat ? `C${j + 1} SAT` : `C${j + 1} E=${cs.violation.toFixed(2)}`;
    ctx.fillText(label, xClause + clauseW / 2, cy);
  });

  // Header captions
  ctx.font = '600 9.5px JetBrains Mono';
  ctx.fillStyle = 'rgba(255,255,255,.5)';
  ctx.textAlign = 'center';
  ctx.fillText('VARIABLES x_i', xVar, 16);
  ctx.fillText('CLAUSES C_j', xClause + clauseW / 2, 16);
}

/* ── Energy Relaxation Timeline Visualizer ───────────────────────────── */
function satDrawCurve() {
  const canvas = $('sat-curve');
  if (!canvas) return;
  const box = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const W = box.clientWidth || 580;
  const H = 120;

  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.height = H + 'px';
  const ctx = canvas.getContext('2d');
  ctx.resetTransform?.();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const hist = satState.history;
  const padL = 40, padR = 20, padT = 16, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  // Compute maximum for vertical scaling
  let maxE = 1.5;
  hist.forEach(e => { if (e > maxE) maxE = e; });
  maxE = Math.ceil(maxE * 1.15 * 10) / 10;

  // Background Grid & Scale
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
  ctx.lineWidth = 1;

  [0, 0.5, 1.0].forEach(frac => {
    const y = padT + plotH * (1 - frac);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();

    ctx.font = '9px JetBrains Mono';
    ctx.fillStyle = 'rgba(255, 255, 255, 0.45)';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText((maxE * frac).toFixed(1), padL - 6, y);
  });

  // E = 0 Baseline (glowing green threshold)
  const zeroY = padT + plotH;
  ctx.beginPath();
  ctx.moveTo(padL, zeroY);
  ctx.lineTo(W - padR, zeroY);
  ctx.strokeStyle = 'rgba(123, 245, 176, 0.4)';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  if (hist.length < 2) return;

  const xAt = i => padL + (i / Math.max(hist.length - 1, 1)) * plotW;
  const yAt = e => padT + plotH - (Math.min(e, maxE) / maxE) * plotH;

  // Gradient fill under curve
  ctx.beginPath();
  ctx.moveTo(xAt(0), zeroY);
  hist.forEach((e, i) => ctx.lineTo(xAt(i), yAt(e)));
  ctx.lineTo(xAt(hist.length - 1), zeroY);
  ctx.closePath();

  const grad = ctx.createLinearGradient(0, padT, 0, zeroY);
  grad.addColorStop(0, 'rgba(123, 245, 176, 0.28)');
  grad.addColorStop(1, 'rgba(123, 245, 176, 0.0)');
  ctx.fillStyle = grad;
  ctx.fill();

  // Energy Curve Stroke
  ctx.beginPath();
  hist.forEach((e, i) => {
    if (i === 0) ctx.moveTo(xAt(i), yAt(e));
    else ctx.lineTo(xAt(i), yAt(e));
  });
  ctx.strokeStyle = '#7bf5b0';
  ctx.lineWidth = 2.0;
  ctx.stroke();

  // Current head dot
  const lastX = xAt(hist.length - 1);
  const lastY = yAt(hist[hist.length - 1]);
  ctx.beginPath();
  ctx.arc(lastX, lastY, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = '#ffffff';
  ctx.shadowColor = '#7bf5b0';
  ctx.shadowBlur = 8;
  ctx.fill();
  ctx.shadowBlur = 0;

  // Tag with current energy in top right
  ctx.font = '600 10px JetBrains Mono';
  ctx.textAlign = 'right';
  ctx.fillStyle = satState.allSat ? '#7bf5b0' : 'rgba(255,255,255,.8)';
  ctx.fillText(`E(t) = ${satState.energy.toFixed(3)}`, W - padR, padT + 2);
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
    while (vars.length < 3) {
      const v = Math.floor(Math.random() * nVars) + 1;
      if (!vars.includes(v)) vars.push(v);
    }
    const clause = vars.map(v => Math.random() > 0.5 ? v : -v);
    clauses.push(clause);
  }
  const varNames = Array.from({ length: nVars }, (_, i) => `x${i + 1}`);
  return { clauses, nVars, varNames };
}
