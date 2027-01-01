"""
Does the paper's own formula already predict the 14-dataset results?

paper : Theorem 5.1, equation (14), a small-feedback (first-order) formula, used here with
        the same feedback b on every feature
ours  : predict_flip.error, the same setting without the small-feedback approximation
Both get the same feature overlap, signal and noise, and nothing is fitted.
Keep with: predict_flip.py, many_datasets_test.py, explain_14.py, many_datasets_results.csv
Needs: numpy, scipy, scikit-learn.   Run:  python compare_with_paper.py
"""
import csv, os, sys
import numpy as np
from scipy.optimize import brentq
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from predict_flip import error
import many_datasets_test as M
from explain_14 import ingredients, LAM

def paper(lam, n, b, s, th, noise):
    """Equation (14) for D = b * I, plus the noise, written in feature directions."""
    T = brentq(lambda T: T - lam - T * np.sum(s / (s + T)) / n, lam * (1 - 1e-12), lam + s.sum() / n + 1)
    e, H = s * th ** 2 / (s + T) ** 2, np.sum((s / (s + T)) ** 2) / n
    bias = T * np.sum(e * (T - 2 * b * s ** 2 / (s + T)))
    return noise + bias + H / (1 - H) * (noise + T ** 2 * np.sum(e * (1 + 2 * b * s / (s + T))))

if __name__ == "__main__":
    path = os.path.join(HERE, "many_datasets_results.csv")
    if "--check" in sys.argv: path = sys.argv[sys.argv.index("--check") + 1]
    got = {}
    for r in csv.DictReader(open(path)):
        got.setdefault(r["dataset"], {})[round(float(r["b"]), 1)] = (float(r["change"]), float(r["change_se"]))
    rows = []
    for name, X, y in M.sources():
        if name not in got: print(f"{name}: no measured results, skipped"); continue
        I = ingredients(X, y); n, rest = I[0], I[1:]; bs = [b for b in got[name] if b > 0]; f = {}
        for label, rule in (("paper", paper), ("ours", error)):
            best = [min(rule(l, n, b, *rest) for l in LAM) for b in [0.0] + bs]
            f[label] = [v - best[0] for v in best[1:]]
        print(f"\n{name}\n   b        " + "".join(f"{b:8.1f}" for b in bs))
        print("   measured " + "".join(f"{got[name][b][0]:+8.4f}" for b in bs))
        for k in f: print(f"   {k:8s} " + "".join(f"{v:+8.4f}" for v in f[k]), flush=True)
        rows += [[name, b, *got[name][b], p, o] for b, p, o in zip(bs, f["paper"], f["ours"])]
    print("\nHelps/hurts right where the measured effect is clear (over 3 standard errors)")
    print("      b      cases   paper    ours")
    for b in sorted({r[1] for r in rows}) + ["all"]:
        k = [r for r in rows if (b == "all" or r[1] == b) and abs(r[2]) > 3 * r[3]]
        print(f"   {b!s:>4}   {len(k):6d}  {sum((r[4] > 0) == (r[2] > 0) for r in k):6d}  {sum((r[5] > 0) == (r[2] > 0) for r in k):6d}")
    for lab, c in (("paper", 4), ("ours", 5)):
        print(f"typical (median) size of the miss, {lab}: {np.median([abs(r[c] - r[2]) for r in rows]):.4f}")
    with open(os.path.join(HERE, "compare_with_paper_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("dataset b measured measured_se paper_formula our_formula".split()); w.writerows(rows)
