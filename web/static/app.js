/* neural circuits — live: define -> train from random weights -> inspect discovery */
let problems = [], selKey = 'xor', customOpen = false;
let cur = null, outIdx = 0, sig = {};
let autoDegree = true;

const $ = id => document.getElementById(id);
const activeObj = () => (cur.n_outputs > 1 && cur.outputs) ? cur.outputs[outIdx] : cur.outputs[0];

document.addEventListener('DOMContentLoaded', async () => {
  bindControls();
  await loadProblems();
  renderChips();
  selectBuiltin('xor', true);   // auto-train XOR so the page demonstrates the loop
});

async function loadProblems() {
  try {
    const r = await fetch('/api/problems');
    problems = r.ok ? await r.json() : [];
  } catch { problems = []; }
}

/* ── chips ──────────────────────────────────────────────────────────── */
function renderChips() {
  const nav = $('chips');
  nav.innerHTML = '';
  problems.forEach(p => {
    const b = document.createElement('button');
    b.className = 'chip' + (!customOpen && selKey === p.key ? ' on' : '');
    b.innerHTML = `${p.name}<small>${p.n_inputs}→${p.n_outputs}</small>`;
    b.onclick = () => selectBuiltin(p.key, true);
    nav.appendChild(b);
  });
  const c = document.createElement('button');
  c.className = 'chip' + (customOpen ? ' on' : '');
  c.textContent = '+ your own truth table';
  c.onclick = () => {
    customOpen = true; selKey = 'custom';
    if (!$('cf-bits').value) $('cf-bits').value = '0110';
    renderChips(); showCustom(); resetDegree();
    updateNeed();
    $('def-info').innerHTML = '<b>custom function</b>write a bitstring for the outputs.';
    train();
  };
  nav.appendChild(c);
}

function selectBuiltin(key, autoTrain) {
  customOpen = false; selKey = key;
  const p = problems.find(x => x.key === key);
  renderChips();
  if (p) {
    $('def-info').innerHTML = `<b>${p.name}</b>${p.description}`;
    $('custom-form').classList.add('hidden');
    resetDegree();
  }
  if (autoTrain) train();
}

function showCustom() { $('custom-form').classList.remove('hidden'); }
function resetDegree() {
  autoDegree = true;
  const n = customOpen ? +$('cf-n').value : (problems.find(x => x.key === selKey)?.n_inputs || 4);
  const s = $('s-degree');
  s.max = n; s.value = n;
  $('v-degree').textContent = 'auto';
}

/* ── controls ───────────────────────────────────────────────────────── */
function bindControls() {
  $('s-degree').addEventListener('input', e => {
    autoDegree = false;
    $('v-degree').textContent = e.target.value;
  });
  $('s-l1').addEventListener('input', e => { $('v-l1').textContent = (e.target.value / 1000).toFixed(3); });
  $('s-epochs').addEventListener('input', e => { $('v-epochs').textContent = e.target.value; });
  $('cf-n').addEventListener('change', () => {
    updateNeed();
    fillBits('parity');
    if (autoDegree) resetDegree();
    if (customOpen) train();
  });
  $('pf-random').onclick = () => { fillBits('random'); if (customOpen) train(); };
  $('pf-parity').onclick = () => { fillBits('parity'); if (customOpen) train(); };
  $('pf-zeros').onclick = () => { fillBits('zeros'); if (customOpen) train(); };
  $('cf-bits').addEventListener('keydown', e => { if (e.key === 'Enter') train(); });
  $('cf-bits2').addEventListener('keydown', e => { if (e.key === 'Enter') train(); });
  updateNeed();
  $('btn-train').onclick = () => train();
  $('btn-rand').onclick = () => setEach(() => Math.random() > .5 ? 1 : 0);
  $('btn-zero').onclick = () => setEach(() => 0);
  $('btn-flip').onclick = () => setEach(n => sig[n] ? 0 : 1);
  window.addEventListener('resize', () => { if (cur) { draw(); drawCurve(); } });
  window.addEventListener('keydown', e => { if (e.key === 'Escape') document.activeElement?.blur?.(); });
}

function updateNeed() {
  const need = 2 ** +$('cf-n').value;
  $('cf-need').textContent = `needs ${need} chars`;
}

function fillBits(kind) {
  const need = 2 ** +$('cf-n').value;
  let s = '';
  for (let i = 0; i < need; i++) {
    if (kind === 'zeros') s += '0';
    else if (kind === 'parity') s += (popcount(i) % 2 ? '1' : '0');
    else s += (Math.random() > .5 ? '1' : '0');
  }
  $('cf-bits').value = s;
  updateNeed();
}

function popcount(i) { let c = 0; while (i) { c += i & 1; i >>= 1; } return c; }

let es = null; // live training stream

function streamURL() {
  const q = new URLSearchParams();
  q.set('epochs', $('s-epochs').value);
  q.set('l1', (+$('s-l1').value / 1000).toString());
  if (!autoDegree) q.set('degree', $('s-degree').value);
  const s = $('s-seed').value.trim();
  if (s !== '') {
    if (!/^-?\d+$/.test(s)) throw new Error('seed must be an integer');
    q.set('seed', s);
  }
  if (customOpen) {
    let bits = $('cf-bits').value.trim();
    if (!bits) {
      fillBits('parity');
      bits = $('cf-bits').value.trim();
    }
    const need = 2 ** +$('cf-n').value;
    if (!/^[01]+$/.test(bits)) throw new Error('output bitstring must be 0/1 only');
    if (bits.length !== need) throw new Error(`output bitstring must be ${need} characters of 0/1 (got ${bits.length})`);

    const bits2 = $('cf-bits2').value.trim();
    if (bits2) {
      if (!/^[01]+$/.test(bits2)) throw new Error('2nd output bitstring must be 0/1 only');
      if (bits2.length !== need) throw new Error(`2nd output bitstring must be ${need} characters (got ${bits2.length})`);
    }

    q.set('n', $('cf-n').value);
    q.append('bits', bits);
    if (bits2) q.append('bits', bits2);
  } else q.set('problem', selKey);
  return '/api/train_stream?' + q.toString();
}

function train() {
  if (es) { es.close(); es = null; }
  const btn = $('btn-train'), st = $('status');
  let url;
  try { url = streamURL(); }
  catch (e) { st.className = 'status err'; st.textContent = e.message; return; }

  btn.disabled = true;
  st.className = 'status training';
  st.textContent = 'connecting…';
  $('cdesc').textContent = 'training…';
  es = new EventSource(url);
  es.onmessage = onStream;
  es.onerror = () => {
    st.className = 'status err';
    st.textContent = 'stream error — check bitstring or server';
    if (es) { es.close(); es = null; }
    btn.disabled = false;
  };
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
    sig = {}; cur.input_names.forEach(n => sig[n] = 0);
    $('cname').textContent = cur.name;
    $('cdesc').textContent = cur.description;
    $('foot-info').textContent = `${cur.name} · deg ${cur.degree} · seed ${cur.seed}`;
    buildOutTabs(); buildInputs(); buildOuts(); buildTT();
    $('cmp').innerHTML = '<tr><td>training…</td><td></td></tr>';
    $('f-poly').textContent = 'random init → watching weights move…';
    $('f-ring').textContent = '…';
    $('f-sparse').textContent = '…';
    evalAll(); drawCurve(); draw();
  } else if (m.t === 'prog') {
    const o = cur.outputs[m.out];
    o.bias = m.bias;
    o.monomials.forEach((mo, i) => {
      mo.weight = m.weights[i];
      mo.active = Math.abs(m.weights[i]) >= 0.05;
    });
    o.history.epoch.push(m.epoch);
    o.history.loss.push(m.loss);
    o.history.accuracy.push(m.accuracy);
    o.history.active.push(m.active);
    if (m.out === outIdx) {
      st.className = 'status training';
      st.textContent = `seed ${cur.seed} · out ${m.out + 1}/${cur.n_outputs} · epoch ${m.epoch}/${m.epochs} · loss ${m.loss} · acc ${m.accuracy}% · ${m.active} terms live`;
      $('f-poly').textContent = `live @epoch ${m.epoch} · loss ${m.loss}`;
      $('f-sparse').textContent = `${m.active} / ${o.monomials.length} terms live (|w| ≥ 0.05)${hiddenNote()}`;
      evalAll(); drawCurve(); draw();
    }
  } else if (m.t === 'out') {
    cur.outputs[m.index] = m.output;
    if (m.index === outIdx) { updateFormula(); evalAll(); drawCurve(); draw(); }
  } else if (m.t === 'done') {
    cur = m.result;
    render();
    const o = activeObj();
    const kept = o.monomials.filter(x => x.active).length;
    st.className = 'status ok';
    st.innerHTML = `<b>${cur.accuracy}% exact</b> · seed ${cur.seed} · ${kept}/${o.monomials.length} terms kept by L1 · ` +
      `${cur.verify_mode} ✓ · ${cur.train_ms} ms`;
    $('foot-info').textContent =
      `${cur.name} · deg ${cur.degree} · ${cur.epochs} epochs · l1 ${cur.l1} · seed ${cur.seed}`;
    if (es) { es.close(); es = null; }
    btn.disabled = false;
  } else if (m.t === 'error') {
    st.className = 'status err';
    st.textContent = m.message;
    $('cdesc').textContent = 'training failed — see status.';
    if (es) { es.close(); es = null; }
    btn.disabled = false;
  }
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
    <tr><td>linear perceptron</td><td>${b.perceptron}%</td></tr>
    <tr><td>mlp (2-layer)</td><td>${b.mlp}%</td></tr>
    <tr class="hi"><td>neural circuit (ours)</td><td>${b.circuit}%</td></tr>`;
}

function updateFormula() {
  const o = activeObj();
  $('f-poly').textContent = o.symbolic_expr;
  $('f-ring').textContent = o.boolean_ring;
  const kept = o.monomials.filter(m => m.active).length;
  $('f-sparse').textContent = `${kept} / ${o.monomials.length} monomials active (${o.history.active.at(-1)} live during training)${hiddenNote()}`;
}

function buildTT() {
  const el = $('tt');
  const outs = cur.output_names;
  let h = `<table><thead><tr>${cur.input_names.map(n => `<th>${n}</th>`).join('')}${outs.map(n => `<th>${n}</th>`).join('')}</tr></thead><tbody>`;
  cur.truth_table.forEach((r, i) => {
    h += `<tr id="row-${i}">` + cur.input_names.map(n => `<td>${r.inputs[n] ?? 0}</td>`).join('');
    if (cur.n_outputs > 1) h += outs.map(n => `<td>${r.outputs[n]}</td>`).join('');
    else h += `<td>${r.output}</td>`;
    h += '</tr>';
  });
  el.innerHTML = h + '</tbody></table>';
  el.querySelectorAll('tr[id]').forEach(tr => tr.onclick = () => {
    const i = +tr.id.split('-')[1], r = cur.truth_table[i];
    cur.input_names.forEach(n => sig[n] = r.inputs[n] || 0);
    evalAll(); draw();
  });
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
  const z = zOf(activeObj());
  $('zval').textContent = (z >= 0 ? '+' : '') + z.toFixed(2);
  const pct = Math.min(50, Math.abs(z) / 8 * 50), fill = $('zfill');
  fill.style.width = pct + '%';
  fill.style.left = z >= 0 ? '50%' : (50 - pct) + '%';
  $('zbadge').textContent = z > 0 ? 'fire · z > 0' : 'inhibit · z ≤ 0';

  if (cur.n_outputs > 1) cur.outputs.forEach(o => {
    const bit = zOf(o) > 0 ? 1 : 0;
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

/* ── training curve (loss / accuracy / active terms) ────────────────── */
function drawCurve() {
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

  cur.input_names.forEach((nm, i) => {
    const on = !!sig[nm];
    if (maxTap[i] !== undefined) wire(x, [[xIn + rIn - 1, inY[i]], [maxTap[i], inY[i]]], on);
    else wire(x, [[xIn + rIn - 1, inY[i]], [xIn + rIn + 16, inY[i]]], false);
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

  if (!m) {
    x.font = '10px JetBrains Mono'; x.textAlign = 'center'; x.textBaseline = 'middle';
    x.fillStyle = 'rgba(255,255,255,.5)';
    x.fillText('random weights — no terms ≥ 0.05 yet', (xGate + xSum) / 2, 18);
  }
}
