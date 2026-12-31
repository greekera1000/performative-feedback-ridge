"""
Can the formula EXPLAIN which datasets are helped and which are hurt?
Uses the files that many_datasets_test.py already downloaded, plus its results.
Keep in the same folder: predict_flip.py, many_datasets_test.py, many_datasets_results.csv
The formula is not adjusted to the measured results in any way.
Needs: numpy, scipy, scikit-learn.   Run:  python explain_14.py
"""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from predict_flip import error
import many_datasets_test as M

LAM = np.geomspace(1e-4, 1e3, 150)

def ingredients(X, y):
    rng = np.random.default_rng(0)                    # same rows as the measured test
    if len(y) > M.MAX_ROWS:
        i = rng.choice(len(y), M.MAX_ROWS, replace=False); X, y = X[i], y[i]
    X = X[:, X.std(0) > 0]
    Z = np.clip((X - X.mean(0)) / X.std(0), -5, 5); Z -= Z.mean(0); t = (y - y.mean()) / y.std(); N, p = Z.shape
    s, V = np.linalg.eigh(Z.T @ Z / N); keep = s > 1e-8; s, V = s[keep], V[:, keep]
    th = V.T @ (Z.T @ t / N) / s
    noise = ((t - Z @ (V @ th)) ** 2).sum() / (N - len(s) - 1)
    return p // 2, s, th, noise

if __name__ == "__main__":
    path = os.path.join(HERE, "many_datasets_results.csv")
    if "--check" in sys.argv: path = sys.argv[sys.argv.index("--check") + 1]
    got = {}
    for r in csv.DictReader(open(path)):
        got.setdefault(r["dataset"], {})[round(float(r["b"]), 1)] = (float(r["change"]), float(r["change_se"]))
    right = total = 0; out = []
    for name, X, y in M.sources():
        if name not in got: print(f"{name}: no measured results, skipped"); continue
        n, s, th, noise = ingredients(X, y); eff = s.sum() ** 2 / (s ** 2).sum()
        best = {b: min(error(l, n, b, s, th, noise) for l in LAM) for b in np.round(M.B, 1)}
        print(f"\n{name}: {n} samples, {X.shape[1]} features that act like {eff:.1f} independent ones")
        bs = [b for b in got[name] if b > 0]
        f = [best[b] - best[0.0] for b in bs]; m = [got[name][b][0] for b in bs]; se = [got[name][b][1] for b in bs]
        print("   b        " + "".join(f"{b:8.1f}" for b in bs))
        print("   measured " + "".join(f"{v:+8.4f}" for v in m))
        print("   formula  " + "".join(f"{v:+8.4f}" for v in f), flush=True)
        for b, a, v, e in zip(bs, f, m, se):
            clear = abs(v) > 3 * e
            if clear: total += 1; right += (a > 0) == (v > 0)
            out.append([name, n, eff, noise, b, v, e, a, clear])
    print(f"\nWhere the measured effect is clear, the formula gets helps/hurts right {right} times out of {total}")
    with open(os.path.join(HERE, "explain_14_results.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("dataset samples effective_features noise b measured measured_se formula clear".split()); w.writerows(out)
