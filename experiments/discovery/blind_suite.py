"""Run every installed EPFL, ISCAS85 and ITC99 netlist. No verifier feedback."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from neural_circuits.hybrid.aiger import read_aiger
from neural_circuits.hybrid.iscas import read_bench
from neural_circuits.hybrid.blind import learn_bits


def certify(aig, graph):
    # Independently evaluate the full cone and hypothesis on all assignments.
    n = aig.n_inputs
    result = Counter()
    for j, node in enumerate(graph.outputs):
        if node is None:
            result["abstained"] += 1
            continue
        gate = graph.gates[node-n] if node >= n else None
        pins = gate.pins if gate else (node,)
        inputs, gates = set(pins), set()
        stack = [aig.outputs[j] >> 1]
        while stack and len(inputs) <= 12 and len(gates) <= 4096:
            t = stack.pop()
            if t > n and t not in gates:
                gates.add(t)
                lhs, a, b = aig.ands[t-n-1]
                assert lhs == 2*t
                stack.extend([a >> 1, b >> 1])
            elif 0 < t <= n:
                inputs.add(t-1)
        if stack or len(inputs) > 12 or len(gates) > 4096:
            result["unchecked"] += 1
            continue
        rows = np.arange(1 << len(inputs))
        v = {0: np.zeros_like(rows)}
        v.update({pin+1: rows >> i & 1 for i, pin in enumerate(sorted(inputs))})
        def lit(t):
            return v[t >> 1] ^ (t & 1)
        for t in sorted(gates):
            _, a, b = aig.ands[t-n-1]
            v[t] = lit(a) & lit(b)
        idx = sum((v[p+1] << i for i, p in enumerate(pins)), v[0])
        expected = lit(aig.outputs[j])
        actual = np.array([gate.table >> int(i) & 1 for i in idx]) if gate else idx
        if not np.array_equal(actual, expected):
            result["refuted"] += 1
        elif np.all(expected == expected[0]):
            result["constant"] += 1
        elif any(np.array_equal(expected, v[p+1]) or np.array_equal(expected, 1-v[p+1]) for p in inputs):
            result["literal"] += 1
        else:
            result["nontrivial"] += 1
    return result


def run(path):
    aig = (read_aiger if path.suffix == ".aig" else read_bench)(str(path))
    graph, queries = learn_bits(aig.n_inputs, aig.simulate)
    counts = certify(aig, graph)
    assert sum(counts.values()) == aig.n_outputs
    return dict(inputs=aig.n_inputs, outputs=aig.n_outputs, queries=queries,
                proven=sum(counts[k] for k in ("constant","literal","nontrivial")), **counts)


if __name__ == "__main__":
    for folder, pattern in [("iscas85","*.bench"),("epfl","*.aig"),("itc99","*.bench")]:
        for path in sorted((Path("data/external")/folder).glob(pattern)):
            try:
                record = run(path)
            except Exception as exc:
                record = dict(error=repr(exc))
            print(json.dumps(dict(suite=folder, circuit=path.stem, **record)), flush=True)
