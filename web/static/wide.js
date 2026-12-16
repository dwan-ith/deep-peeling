const wideStudio = (() => {
  const el = key => $('wide-' + key);
  let model, words, timer, pending, trace = [];
  const pause = () => {
    clearInterval(timer);
    timer = null;
    el('play').textContent = '▶ Trace';
  };
  function clearRun() {
    pause();
    pending?.abort();
    model = pending = null;
    el('result').hidden = true;
    el('save').disabled = true;
    el('run').disabled = false;
    el('stats').textContent = el('status').textContent = '';
    el('empty').hidden = false;
    el('empty').textContent = 'Learn an adder to explore its carry chain.';
  }
  function configure() {
    const expr = $('fb-expr'), box = document.querySelector('.fx-hint');
    const match = expr.value.trim().match(/^([a-z])\s*\+\s*([a-z])$/);
    const wide = wordBits > 5 && match && match[1] !== match[2];
    clearRun();
    $('classic').classList.toggle('hidden', !!wide);
    $('wide').classList.toggle('hidden', !wide);
    document.querySelectorAll('[data-width]').forEach(b =>
      b.setAttribute('aria-pressed', !!match && +b.dataset.width === wordBits));
    if (!wide) return false;
    words = match.slice(1);
    if (es) { es.close(); es = null; }
    stopPlayer();
    cur = fn = null;
    $('btn-train').disabled = false;
    expr.classList.remove('bad');
    box.classList.remove('err');
    $('fb-head').textContent = 'f(' + words.join(', ') + ') =';
    $('fb-shape').textContent = 2*wordBits + ' in → ' + (wordBits+1) + ' out';
    $('fb-msg').textContent = 'Wide mode · unsigned addition · two distinct letters · Enter to run';
    el('name').textContent = wordBits + '-bit adder';
    $('foot-info').textContent = 'Sampled learning · no membership queries';
    return true;
  }
  async function run() {
    clearRun();
    for (const id of ['rows','seed']) {
      el(id).required = true;
      if (!el(id).reportValidity()) return;
    }
    const request = pending = new AbortController();
    el('run').disabled = true;
    el('empty').textContent = 'Learning shuffled wiring and checking all outputs with Z3…';
    const params = new URLSearchParams({width:wordBits,rows:el('rows').value,seed:el('seed').value});
    try {
      const response = await fetch('/api/wide/add?' + params, {signal:request.signal,cache:'no-store'});
      if (!response.ok) throw Error('Run failed. Check the server and input settings.');
      const data = await response.json();
      if (pending !== request) return;
      model = data;
      const proven = data.status === 'unsat';
      el('stats').innerHTML = [['Outputs fitted',data.fitted+'/'+(data.width+1)],
        ['Examples',data.rows],['Fit time',data.fit_ms+' ms'],
        ['Z3 check',proven?'✓ Proven':({incomplete:'Not run',sat:'Refuted',unknown:'Unknown'})[data.status]]]
        .map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('');
      el('save').disabled = false;
      if (!proven) {
        el('empty').textContent = 'No verified model. Try more examples or a different seed.';
        return;
      }
      el('status').textContent = 'Z3 proved all '+(data.width+1)+' bits over 2^'+2*data.width+' input combinations in '+data.proof_ms+' ms.';
      el('empty').hidden = true;
      el('result').hidden = false;
      el('an').textContent = words[0];
      el('bn').textContent = words[1];
      el('slider').max = data.width-1;
      preset(max(),1n);
    } catch (err) {
      if (pending === request) el('empty').textContent = err.message;
    } finally {
      if (pending === request) el('run').disabled = false;
    }
  }

  const max = () => (1n << BigInt(model.width))-1n;
  const hex = v => '0x'+v.toString(16).toUpperCase();
  function preset(a,b) {
    el('a').value = hex(a);
    el('b').value = hex(b);
    el('slider').value = 0;
    evaluate();
  }
  function evaluate() {
    pause();
    const raw = [el('a').value.trim(),el('b').value.trim()];
    if (!raw.every(v => /^(?:\d+|0x[\da-f]+|0b[01]+)$/i.test(v) && v.length<=140 && BigInt(v)<=max())) {
      el('answer').textContent = '—';
      el('check').textContent = 'Use unsigned decimal, 0x hex or 0b binary within '+model.width+' bits.';
      el('trace').hidden = true;
      return;
    }
    const values = raw.map(BigInt), w = model.width;
    let carry = 0, answer = 0n;
    trace = model.stages.map(stage => {
      const [x,y] = stage.inputs.map(i => Number((values[Math.floor(i/w)] >> BigInt(i%w)) & 1n));
      const cin = carry, sum = x ^ y ^ cin;
      carry = (x & y) | ((x ^ y) & cin);
      answer |= BigInt(sum) << BigInt(stage.output);
      return {x,y,cin,sum,carry,...stage};
    });
    answer |= BigInt(carry) << BigInt(model.carry_output);
    el('answer').textContent = hex(answer);
    el('check').textContent = (answer === values[0]+values[1] ? '✓ Matches' : 'Mismatch')+' · decimal '+answer+' · carry-out '+carry;
    el('trace').hidden = false;
    $('carry-summary').textContent = trace.filter(t=>t.carry).length+' / '+w+' carries';
    $('carry-map').innerHTML = trace.map((t,i)=>'<button data-bit="'+i+'" aria-label="Bit '+i+', carry '+t.carry+'" class="'+(t.carry?'lit':'')+'">'+i+'</button>').join('');
    select(+el('slider').value);
  }
  function select(i) {
    const t = trace[i];
    if (!t) return;
    el('slider').value = i;
    el('index').textContent = 'Bit '+i;
    el('prev').disabled = i===0;
    el('next').disabled = i===trace.length-1;
    $('carry-map').querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
    const names = t.inputs.map(k=>words[Math.floor(k/model.width)]+'['+(k%model.width)+']');
    el('gates').innerHTML = '<div>Recovered pins '+t.pins.join(' · ')+'<strong>'+names[0]+' = '+t.x+' &nbsp; '+names[1]+' = '+t.y+'</strong></div>'+
      '<div>Carry in<strong>'+t.cin+'</strong></div><div>Sum · XOR<strong>'+t.sum+'</strong></div><div>Carry out · MAJ<strong>'+t.carry+'</strong></div>';
  }
  el('run').onclick = run;
  for (const id of ['rows','seed']) el(id).oninput = clearRun;
  for (const id of ['a','b']) el(id).oninput = evaluate;
  el('max').onclick = () => preset(max(),1n);
  el('zero').onclick = () => preset(0n,0n);
  el('rand').onclick = () => {
    const random = () => crypto.getRandomValues(new Uint32Array(4)).reduce((v,x)=>(v<<32n)|BigInt(x),0n)&max();
    preset(random(),random());
  };
  $('carry-map').onclick = e => {pause(); select(+e.target.dataset.bit);};
  el('slider').oninput = e => {pause(); select(+e.target.value);};
  el('prev').onclick = () => {pause(); select(+el('slider').value-1);};
  el('next').onclick = () => {pause(); select(+el('slider').value+1);};
  el('play').onclick = () => {
    if (timer) return pause();
    if (+el('slider').value===trace.length-1) select(0);
    el('play').textContent = 'Ⅱ Pause';
    timer = setInterval(()=>{
      const next = +el('slider').value+1;
      select(next);
      if (next>=trace.length-1) pause();
    },180);
  };
  el('save').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify({...model,words},null,2)],{type:'application/json'}));
    a.download = 'adder-'+model.width+'-seed-'+model.seed+'.json';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  return {configure,run,pause};
})();
