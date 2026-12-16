import json

d = json.load(open("bench_results.json"))
for r in d:
    p = r["problem"]["name"]
    pn = r["models"].get("polynomial_neuron", {})
    cc = r["models"].get("compositional_circuit", {})
    g_pn = pn.get("compiled_gates", {}).get("n_gates")
    d_pn = pn.get("compiled_gates", {}).get("depth")
    g_qm = r["models"].get("gates_qm", {}).get("gates", {}).get("n_gates")
    d_qm = r["models"].get("gates_qm", {}).get("gates", {}).get("depth")
    mn = r["models"].get("minimal_threshold", {})
    print(
        f"{p[:22]:<22} pn(terms={pn.get('active_terms')},deg={pn.get('max_degree')}) "
        f"gates={g_pn}/{d_pn} | qm gates={g_qm}/{d_qm} | "
        f"min(deg={mn.get('min_degree')},terms={mn.get('min_terms')}) | "
        f"comp(success={cc.get('success_rate')},terms={cc.get('active_terms')})"
    )
