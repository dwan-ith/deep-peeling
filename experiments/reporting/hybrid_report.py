"""
Turn results/hybrid/*.jsonl into tables (REPORT.md) and figures (PNG).

    python experiments/reporting/hybrid_report.py

"Samples to success" for (method, family, n) is the smallest training-set
size N in the grid at which at least 2 of the 3 seeds reach test accuracy
>= 0.99.  If no N up to the largest in the grid works, it is reported as
"> N_max" and drawn as an open marker at the top of the plot.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np  # noqa: E402

from neural_circuits.hybrid.bench import BUDGETS, DLGN_KW, SUCCESS_ACC  # noqa: E402
from neural_circuits.hybrid.tasks import DESCRIPTIONS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "hybrid")

METHOD_ORDER = ["peel", "mlp", "dlgn", "logistic", "tree", "gboost", "gauss"]
LABEL = {
    "peel": "peel-and-learn (ours)",
    "mlp": "MLP (gradient)",
    "dlgn": "logic-gate net (gradient)",
    "logistic": "logistic regression",
    "tree": "decision tree",
    "gboost": "gradient boosting",
    "gauss": "Gaussian elimination",
}
# reference categorical palette, fixed order (dataviz skill), plus a marker per
# method so identity never rests on colour alone
COLOR = dict(zip(METHOD_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
MARKER = dict(zip(METHOD_ORDER, ["o", "s", "^", "D", "v", "P", "X"]))


def load(name):
    path = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(path):
        return []
    rows, broken = [], 0
    with open(path) as f:
        for l in f:
            if not l.strip():
                continue
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:  # a line cut off by a concurrent writer
                broken += 1
    if broken:
        print(f"[report] {name}: skipped {broken} malformed lines")
    if name == "E":  # sequential experiment: keep one row per cell
        rows = list({(r["family"], r["n"], r["N"], r["seed"]): r for r in rows}.values())
    # an errored run is missing data, not a failure of the method
    bad = [r for r in rows if r.get("error")]
    if bad:
        print(f"[report] {name}: ignoring {len(bad)} errored runs")
    return [r for r in rows if not r.get("error")]


def samples_to_success(rows, key_fields):
    """{key: (N* or None, N_max)} using the 2-of-3-seeds rule."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = tuple(r[f] if not isinstance(r[f], dict) else json.dumps(r[f], sort_keys=True) for f in key_fields)
        by[k][r["N"]].append(bool(r.get("success")))
    out = {}
    for k, perN in by.items():
        Ns = sorted(perN)
        hit = None
        for N in Ns:
            s = perN[N]
            if sum(s) >= max(1, int(np.ceil(2 * len(s) / 3))):
                hit = N
                break
        out[k] = (hit, Ns[-1])
    return out


def fmt_n(v):
    hit, nmax = v
    return f"{hit:,}" if hit is not None else f"> {nmax:,}"


# --------------------------------------------------------------------------- #
def figure_scaling(rows_A, rows_A2, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = ["par_and_thr", "mod3_and_thr", "code_and_weight", "thr_only", "par_only", "par_xor_thr"]
    sts = samples_to_success(rows_A + rows_A2, ["method", "family", "n"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True)
    ytop = 2 ** 17.2
    for ax, fam in zip(axes.flat, fams):
        for m in METHOD_ORDER:
            pts = sorted((k[2], v) for k, v in sts.items() if k[0] == m and k[1] == fam)
            if not pts:
                continue
            xs = [n for n, _ in pts]
            # draw the line only through solved points; unsolved widths get an
            # open marker on the ceiling, so the eye doesn't read them as data
            solved_pts = [(n, v[0]) for n, v in pts if v[0] is not None]
            if solved_pts:
                ax.plot(*zip(*solved_pts), color=COLOR[m], lw=2, alpha=0.9, zorder=2)
            for x, (n, v) in zip(xs, pts):
                solved = v[0] is not None
                ax.scatter(
                    [x], [v[0] if solved else ytop], s=46, marker=MARKER[m],
                    facecolor=COLOR[m] if solved else "white", edgecolor=COLOR[m],
                    linewidth=1.6, zorder=3,
                )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_title(f"{fam}\n{DESCRIPTIONS[fam]}", fontsize=9.5, loc="left", color="#222")
        ax.axhline(ytop, color="#bbb", lw=0.8, ls=":")
        ax.grid(True, which="major", color="#e8e8e8", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8.5, colors="#555")
    for ax in axes[1]:
        ax.set_xlabel("input width n", fontsize=9.5, color="#333")
    fig.supylabel("training examples to reach 99% test accuracy (log scale)", fontsize=10, color="#333")
    for ax in axes.flat:
        ax.text(0.99, 0.985, "not solved ↑", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color="#888")
    handles = [
        plt.Line2D([], [], color=COLOR[m], marker=MARKER[m], lw=2, markersize=7, label=LABEL[m])
        for m in METHOD_ORDER
    ]
    handles.append(plt.Line2D([], [], color="#888", marker="o", lw=0, markerfacecolor="white", label="open marker: not solved by 65,536 examples"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Samples needed vs input width (2 of 3 seeds at >= 99% test accuracy)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_degree(rows_D, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for r in rows_D:
        r["k"] = r["params"]["k_mod"]
    sts = samples_to_success(rows_D, ["method", "k"])
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ytop = 2 ** 17.2
    for m in METHOD_ORDER:
        pts = sorted((k[1], v) for k, v in sts.items() if k[0] == m)
        if not pts:
            continue
        xs = [k for k, _ in pts]
        ys = [v[0] if v[0] is not None else ytop for _, v in pts]
        ax.plot(xs, ys, color=COLOR[m], lw=2)
        for x, (_, v) in zip(xs, pts):
            solved = v[0] is not None
            ax.scatter([x], [v[0] if solved else ytop], s=46, marker=MARKER[m], facecolor=COLOR[m] if solved else "white", edgecolor=COLOR[m], linewidth=1.6, zorder=3, label=None)
        ax.annotate(LABEL[m], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, color="#333", va="center")
    ax.set_yscale("log", base=2)
    ax.axhline(ytop, color="#bbb", lw=0.8, ls=":")
    ax.set_xlabel("size k of the hidden parity (n = 64, AND majority-of-7)", fontsize=9.5)
    ax.set_ylabel("examples to 99% test accuracy", fontsize=9.5)
    ax.set_title("Parity size vs samples needed (open marker = not solved by 65,536)", fontsize=10.5, loc="left")
    ax.grid(True, color="#e8e8e8", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0.5, 10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    A, A2, B, C, D, E, F, G, H, I = (load(x) for x in ("A", "A2", "B", "C", "D", "E", "F", "G", "H", "I"))
    lines = ["# Threshold-modular benchmark: results", ""]
    lines += [
        f"Generated by `experiments/reporting/hybrid_report.py`. Success = test accuracy >= {SUCCESS_ACC} on 20,000 fresh examples; "
        "\"samples to success\" = smallest N in {128, ..., 65,536} where >= 2 of 3 seeds succeed.",
        "",
        f"Compute budgets: MLP {BUDGETS['mlp']} Adam steps (2x256 ReLU); logic-gate net {BUDGETS['dlgn']} steps "
        f"({DLGN_KW['layers']} layers x {DLGN_KW['width']} gates). Failures of gradient methods are failures *at these budgets*.",
        "",
    ]

    if A or A2:
        sts = samples_to_success(A + A2, ["method", "family", "n"])
        fams = sorted({k[1] for k in sts})
        ns = sorted({k[2] for k in sts})
        lines += ["## A. Samples to success vs input width", ""]
        for fam in fams:
            lines += [f"### {fam} — {DESCRIPTIONS.get(fam, '')}", ""]
            lines += ["| method | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---:|" * len(ns)]
            for m in METHOD_ORDER:
                cells = [fmt_n(sts[(m, fam, n)]) if (m, fam, n) in sts else "—" for n in ns]
                if any(c != "—" for c in cells):
                    lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
            lines.append("")
        # exact-proof rate of peel at its success points
        peel = [r for r in A + A2 if r["method"] == "peel" and r.get("success")]
        if peel:
            proven = sum(1 for r in peel if r.get("proven"))
            lines += [f"Peel-and-learn: of {len(peel)} successful runs, **{proven} were proven exactly equal to the ground truth by Z3** "
                      f"(the rest: exact on the training set but not identical to the truth; see `proof_status`).", ""]
        figure_scaling(A, A2, os.path.join(RES, "fig_scaling.png"))
        lines += ["![scaling](fig_scaling.png)", ""]

    if B:
        lines += ["## B. All families at n = 64 (mean test accuracy over 3 seeds)", ""]
        for N in sorted({r["N"] for r in B}):
            lines += [f"### N = {N:,} training examples", ""]
            fams = [f for f in DESCRIPTIONS if any(r["family"] == f for r in B)]
            lines += ["| family | prediction | " + " | ".join(LABEL[m] for m in METHOD_ORDER) + " | peel proven |",
                      "|---|---|" + "---:|" * (len(METHOD_ORDER) + 1)]
            for fam in fams:
                cells, pred, prov = [], "", ""
                for m in METHOD_ORDER:
                    rs = [r for r in B if r["family"] == fam and r["method"] == m and r["N"] == N and r.get("test_acc") is not None]
                    pred = pred or (rs[0]["prediction"] if rs else "")
                    cells.append(f"{np.mean([r['test_acc'] for r in rs]):.3f}" if rs else "—")
                    if m == "peel" and rs:
                        prov = f"{sum(bool(r.get('proven')) for r in rs)}/{len(rs)}"
                lines.append(f"| {fam} | {pred} | " + " | ".join(cells) + f" | {prov} |")
            lines.append("")

    if C:
        lines += ["## C. Label noise (par_and_thr, n = 64, N = 16,384; accuracy on clean test labels)", ""]
        etas = sorted({r["noise"] for r in C})
        lines += ["| method | " + " | ".join(f"noise {e:g}" for e in etas) + " |", "|---|" + "---:|" * len(etas)]
        variants = [("peel", {}, "peel (exact mode)"), ("peel", "robust", "peel (RANSAC mode)"), ("mlp", {}, LABEL["mlp"]), ("gboost", {}, LABEL["gboost"]), ("tree", {}, LABEL["tree"])]
        for m, kw, lab in variants:
            cells = []
            for e in etas:
                rs = [r for r in C if r["method"] == m and r["noise"] == e and ((kw == "robust") == bool(r["method_kw"]))]
                cells.append(f"{np.mean([r['test_acc'] for r in rs]):.3f}" if rs else "—")
            lines.append(f"| {lab} | " + " | ".join(cells) + " |")
        lines.append("")

    if D:
        for r in D:
            r["k"] = r["params"]["k_mod"]
        sts = samples_to_success(D, ["method", "k"])
        ks = sorted({k[1] for k in sts})
        lines += ["## D. Size of the hidden parity (n = 64)", "",
                  "| method | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---:|" * len(ks)]
        for m in METHOD_ORDER:
            if any(k[0] == m for k in sts):
                lines.append(f"| {LABEL[m]} | " + " | ".join(fmt_n(sts[(m, k)]) if (m, k) in sts else "—" for k in ks) + " |")
        lines.append("")
        figure_degree(D, os.path.join(RES, "fig_degree.png"))
        lines += ["![degree](fig_degree.png)", ""]

    if E:
        lines += ["## E. Certification from few examples (counterexample-guided, Z3 equivalence queries)", "",
                  "| family | n | N | proven | mean rounds | mean seconds |", "|---|---:|---:|---:|---:|---:|"]
        groups = defaultdict(list)
        for r in E:
            groups[(r["family"], r["n"], r["N"])].append(r)
        for (fam, n, N), rs in sorted(groups.items()):
            lines.append(f"| {fam} | {n} | {N:,} | {sum(r['proven'] for r in rs)}/{len(rs)} | "
                         f"{np.mean([r['rounds'] for r in rs]):.1f} | {np.mean([r['seconds'] for r in rs]):.1f} |")
        lines.append("")

    if F:
        lines += ["## F. Ablation: residual threshold by LP vs the classical perceptron rule", "",
                  "| family | N | LP: success / proven | perceptron: success / proven | LP s | perceptron s |", "|---|---:|---:|---:|---:|---:|"]
        groups = defaultdict(list)
        for r in F:
            groups[(r["family"], r["N"], r["method_kw"].get("residual"))].append(r)
        for fam in sorted({k[0] for k in groups}):
            for N in sorted({k[1] for k in groups}):
                a, b = groups.get((fam, N, "lp"), []), groups.get((fam, N, "perceptron"), [])
                f = lambda rs: f"{sum(bool(r.get('success')) for r in rs)}/{len(rs)} / {sum(bool(r.get('proven')) for r in rs)}" if rs else "—"
                t = lambda rs: f"{np.mean([r['fit_seconds'] for r in rs]):.1f}" if rs else "—"
                lines.append(f"| {fam} | {N:,} | {f(a)} | {f(b)} | {t(a)} | {t(b)} |")
        lines.append("")

    if G:
        def variant(r):
            if r["method"] != "peel":
                return LABEL.get(r["method"], r["method"])
            d = (r.get("method_kw") or {}).get("degree", 1)
            return f"peel, degree {d}"
        for r in G:
            r["variant"] = variant(r)
        sts = samples_to_success(G, ["variant", "family", "n"])
        lines += ["## G. Polynomial peeling (families linear peeling cannot learn)", "",
                  "Samples to success; *proven* = Z3 equivalence with the ground truth at the success point.", ""]
        for fam in sorted({r["family"] for r in G}):
            ns = sorted({r["n"] for r in G if r["family"] == fam})
            lines += [f"### {fam} — {DESCRIPTIONS.get(fam, '')}", "",
                      "| method | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---:|" * len(ns)]
            for v in sorted({r["variant"] for r in G if r["family"] == fam}):
                cells = []
                for n in ns:
                    if (v, fam, n) not in sts:
                        cells.append("—")
                        continue
                    c = fmt_n(sts[(v, fam, n)])
                    hit = sts[(v, fam, n)][0]
                    if hit is not None and v.startswith("peel"):
                        rs = [r for r in G if r["variant"] == v and r["family"] == fam and r["n"] == n and r["N"] == hit]
                        c += f" ({sum(bool(r.get('proven')) for r in rs)}/{len(rs)} proven)"
                    cells.append(c)
                lines.append(f"| {v} | " + " | ".join(cells) + " |")
            lines.append("")

    if H:
        sts = samples_to_success(H, ["method", "family", "n"])
        lines += ["## H. XOR peeling (parity of 2 XOR threshold; adder sum bit)", "",
                  "Samples to success. For `adder_sum` the carry has weights 2^i, which random examples cannot pin "
                  "down exactly (low bits matter on a 2^-k fraction of inputs), so success there is accuracy >= 0.99, "
                  "not a proof.", ""]
        for fam in sorted({r["family"] for r in H}):
            ns = sorted({r["n"] for r in H if r["family"] == fam})
            lines += [f"### {fam} — {DESCRIPTIONS.get(fam, '')}", "",
                      "| method | " + " | ".join(f"n={n}" for n in ns) + " |", "|---|" + "---:|" * len(ns)]
            for m in METHOD_ORDER:
                if any((m, fam, n) in sts for n in ns):
                    lines.append(f"| {LABEL[m]} | " + " | ".join(fmt_n(sts[(m, fam, n)]) if (m, fam, n) in sts else "—" for n in ns) + " |")
            pr = [r for r in H if r["family"] == fam and r["method"] == "peel" and r.get("success")]
            if pr:
                lines.append(f"Peel successes proven equal to the truth by Z3: {sum(bool(r.get('proven')) for r in pr)}/{len(pr)}.")
                lines.append("")
            lines.append("")

    if I:
        lab = {"peel": "peel alone (tree fallback)", "peel_front": "peel + boosting residual",
               "peel_mlp": "**peel + MLP residual (neural hybrid)**", "mlp": "MLP alone", "gboost": "boosting alone"}
        lines += ["## I. Neural hybrid: parity AND (threshold A OR threshold B)", "",
                  "The residual inside the parity subspace is an OR of two thresholds, not a single halfspace, so exact "
                  "peeling cannot finish it, and the parity defeats gradient training. Mean test accuracy over 3 seeds.", ""]
        for variant in sorted({json.dumps(r["params"], sort_keys=True) for r in I}):
            pv = json.loads(variant)
            title = "dense weighted thresholds of 20 inputs" if pv.get("weighted") else "majorities of 7"
            for n in sorted({r["n"] for r in I if json.dumps(r["params"], sort_keys=True) == variant}):
                rs = [r for r in I if json.dumps(r["params"], sort_keys=True) == variant and r["n"] == n]
                Ns = sorted({r["N"] for r in rs})
                lines += [f"### {title}, n = {n}", "",
                          "| method | " + " | ".join(f"N={N:,}" for N in Ns) + " |", "|---|" + "---:|" * len(Ns)]
                for m in ("peel", "peel_front", "peel_mlp", "mlp", "gboost"):
                    cells = []
                    for N in Ns:
                        v = [r["test_acc"] for r in rs if r["method"] == m and r["N"] == N and r.get("test_acc") is not None]
                        cells.append(f"{np.mean(v):.3f}" if v else "—")
                    lines.append(f"| {lab[m]} | " + " | ".join(cells) + " |")
                lines.append("")

    with open(os.path.join(RES, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", os.path.join(RES, "REPORT.md"))


if __name__ == "__main__":
    main()
