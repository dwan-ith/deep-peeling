const wideStudio = (() => {
  let pending = null, words = ['a', 'b'];

  function wideRows() {
    return Math.max(16, Math.round((+$('s-examples').value / 100) * 256));
  }

  function configure() {
    const expr = $('fb-expr'), box = document.querySelector('.fx-hint');
    const match = expr.value.trim().match(/^([a-z])\s*\+\s*([a-z])$/);
    const wide = wordBits > 5 && match && match[1] !== match[2];
    $('classic').classList.remove('hidden');
    $('wide').classList.add('hidden');
    document.querySelectorAll('[data-width]').forEach(b =>
      b.setAttribute('aria-pressed', !!match && +b.dataset.width === wordBits));
    if (!wide) {
      pending?.abort();
      pending = null;
      return false;
    }

    words = match.slice(1).sort();
    if (es) { es.close(); es = null; }
    stopPlayer();
    expr.classList.remove('bad');
    box.classList.remove('err');

    const W = wordBits, nIn = 2 * W, nOut = W + 1;
    const names = words.flatMap(v => [...Array(W).keys()].map(k => v + k));
    const onames = [...Array(nOut).keys()].map(k => 'f' + k);
    fn = {
      isWide: true, W, names, onames, nIn, nOut, vars: words.slice(),
      name: `f(${words.join(', ')}) = ${expr.value.trim()}`,
      desc: `${W}-bit words ${words.join(', ')} · ${nIn} inputs · ${nOut} output bits (f0 = least significant)`,
    };

    $('fb-head').textContent = `f(${words.join(', ')}) =`;
    $('fb-shape').textContent = `${nIn} in → ${nOut} out`;
    $('fb-msg').textContent = `2^${nIn} rows · wide learner sees ${wideRows()} random examples + Z3 proof`;
    $('def-info').innerHTML = `<b>${esc(fn.name)}</b>${esc(fn.desc)}`;
    $('btn-train').disabled = false;
    return true;
  }

  function buildResult(data) {
    const W = data.width, nIn = 2 * W, nOut = W + 1;
    const names = words.flatMap(v => [...Array(W).keys()].map(k => v + k));
    const onames = [...Array(nOut).keys()].map(k => 'f' + k);
    const inName = idx => names[idx] || ('x' + idx);

    const nodes = [];
    const outputIds = new Array(nOut).fill(null);
    const stageDefs = new Array(nOut);
    let prevCarryId = null;

    if (data.stages && data.stages.length === W) {
      data.stages.forEach((st, k) => {
        const [ia, ib] = st.inputs;
        const na = inName(ia), nb = inName(ib);
        const sumId = `s${k}`;
        if (k === 0) {
          nodes.push({
            id: sumId, name: `f${k}`, sym: 'XOR', label: '⊕',
            def: `${na} ^ ${nb}`,
            ins: [{ input: ia }, { input: ib }], depth: 1,
          });
          const carryId = `c${k}`;
          nodes.push({
            id: carryId, name: carryId, sym: 'AND', label: `${na}·${nb}`,
            def: `${na} & ${nb}`,
            ins: [{ input: ia }, { input: ib }], depth: 1,
          });
          prevCarryId = carryId;
          stageDefs[k] = `${na} ^ ${nb}`;
        } else {
          const pc = prevCarryId;
          nodes.push({
            id: sumId, name: `f${k}`, sym: 'XOR', label: '⊕',
            def: `${na} ^ ${nb} ^ ${pc}`,
            ins: [{ input: ia }, { input: ib }, { node: pc }], depth: k + 1,
          });
          const carryId = `c${k}`;
          nodes.push({
            id: carryId, name: carryId, sym: 'COUNT', label: 'MAJ',
            def: `(${na} + ${nb} + ${pc}) >= 2`,
            ins: [{ input: ia }, { input: ib }, { node: pc }], depth: k + 1,
          });
          prevCarryId = carryId;
          stageDefs[k] = `${na} ^ ${nb} ^ ${pc}`;
        }
        outputIds[k] = sumId;
      });
      if (prevCarryId) {
        outputIds[W] = prevCarryId;
        const last = data.stages[W - 1];
        const [la, lb] = last.inputs;
        stageDefs[W] = W === 1
          ? `${inName(la)} & ${inName(lb)}`
          : `(${inName(la)} + ${inName(lb)} + c${W - 2}) >= 2`;
      }
    }

    const proven = data.status === 'unsat';
    const outputs = onames.map((nm, k) => ({
      name: nm,
      symbolic_expr: stageDefs[k] || '—',
      definition: stageDefs[k] || 'unsolved — try more examples',
      boolean_ring: stageDefs[k] || '—',
      verified: proven,
      accuracy: proven ? 100 : Math.round(100 * data.fitted / nOut),
      n_terms: k < 12 ? (k === 0 ? 2 : Math.pow(2, k + 1) - 1) : `~2^${k + 1}`,
      monomials: [],
    }));

    const solvedPct = Math.round(100 * data.fitted / nOut);
    return {
      isWide: true,
      W,
      vars: words.slice(),
      name: fn.name,
      description: fn.desc,
      n_inputs: nIn,
      n_outputs: nOut,
      input_names: names,
      output_names: onames,
      outputs,
      truth_table: [],
      sample_rows: data.sample_rows || [],
      examples: $('s-examples').value,
      seed: data.seed,
      train_ms: Math.round((data.fit_ms || 0) + (data.proof_ms || 0)),
      accuracy: proven ? 100 : solvedPct,
      verify_mode: proven ? `Z3 unsat (${data.proof_ms} ms)` : `Z3 ${data.status}`,
      baselines: {
        perceptron: '—',
        mlp: '—',
        circuit: proven ? 100 : solvedPct,
      },
      deep: {
        proven,
        proven_outputs: proven ? nOut : data.fitted,
        rows_given: data.rows,
        rows_total: `2^${nIn}`,
        membership: false,
        queries: 0,
        hidden: W,
        depth: W,
        nodes,
        outputs: outputIds,
        rounds: {
          round: [1, 2],
          solved: [Math.round(100 * Math.min(data.fitted, 1) / nOut), solvedPct],
          examples: [data.rows, data.rows],
        },
      },
    };
  }

  async function run() {
    if (!fn || !fn.isWide) return;
    pending?.abort();
    const request = pending = new AbortController();
    const btn = $('btn-train'), st = $('status');
    btn.disabled = true;
    st.className = 'status training';

    const rows = wideRows();
    const seedVal = $('s-seed').value.trim();
    const seed = /^-?\d+$/.test(seedVal) ? ((+seedVal) >>> 0) : 0;
    st.textContent = `learning ${fn.W}-bit adder from ${rows} random examples & verifying with Z3…`;
    $('cdesc').textContent = 'learning shuffled wiring & proving with Z3…';

    const params = new URLSearchParams({ width: fn.W, rows, seed });
    try {
      const response = await fetch('/api/wide/add?' + params, { signal: request.signal, cache: 'no-store' });
      if (!response.ok) throw new Error('Run failed. Check the server and input settings.');
      const data = await response.json();
      if (pending !== request) return;
      const result = buildResult(data);
      cur = { _hist: null };
      sig = {};
      result.input_names.forEach(n => sig[n] = 0);
      finish(result);
    } catch (err) {
      if (pending === request && err.name !== 'AbortError') {
        st.className = 'status err';
        st.textContent = err.message;
        btn.disabled = false;
      }
    }
  }

  return { configure, run, pause: () => {} };
})();
