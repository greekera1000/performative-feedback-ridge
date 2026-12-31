"""
When does feedback stop helping?  Sweeps the sample size on real features.

For each sample size, feedback b is compared with NO feedback, each using its
own best penalty.   change < 0: feedback helps.   change > 0: feedback hurts.
Feedback is simulated: next labels = y + b * (model's prediction).
Needs: numpy, scikit-learn.   Run:  python crossover_test.py
"""
import csv
import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.preprocessing import PolynomialFeatures

B = np.array([0.0, 0.1, 0.3, 0.6, 0.9])
LAM = np.geomspace(1e-3, 1e2, 31)
ROUNDS, REPS = 50, 200

def datasets():
    d = load_diabetes()
    X = PolynomialFeatures(2, include_bias=False).fit_transform(d.data / d.data.std(0))
    yield "diabetes", X, d.target, [16, 32, 64, 128, 256]
    c = load_breast_cancer()
    yield "breast cancer", c.data, c.target.astype(float), [8, 15, 30, 60, 128, 256]

def run(X, y, n, seed=1):
    rng = np.random.default_rng(seed)
    N, p = X.shape
    err = np.zeros((REPS, len(B), len(LAM)))
    for r in range(REPS):
        idx = rng.permutation(N); te, tr = idx[:N // 3], idx[N // 3:]
        mu, sd, my, sy = X[tr].mean(0), X[tr].std(0), y[tr].mean(), y[tr].std()
        Z, t = (X - mu) / sd, (y - my) / sy
        th = np.zeros((p, len(B) * len(LAM)))
        bb, ll = np.repeat(B, len(LAM)), np.tile(LAM, len(B))
        for _ in range(ROUNDS):
            i = rng.choice(tr, n, replace=False)
            A = Z[i]
            w, V = np.linalg.eigh(A.T @ A / n)
            w = np.maximum(w, 0)[:, None]
            g = V.T @ (A.T @ t[i] / n)
            th = V @ ((g[:, None] + bb * w * (V.T @ th)) / (w + ll))
        e = ((Z[te] @ th - t[te][:, None]) ** 2).mean(0)
        err[r] = e.reshape(len(B), len(LAM))
    return err

if __name__ == "__main__":
    rows = []
    for name, X, y, sizes in datasets():
        print(f"\n{name}: {X.shape[1]} features")
        for n in sizes:
            err = run(X, y, n)
            best = err[::2].mean(0).argmin(1)          # choose penalty on half
            s = err[1::2][:, np.arange(len(B)), best]  # score on the other half
            print(f"  n={n:3d}  error without feedback={s[:, 0].mean():.3f}")
            for j in range(1, len(B)):
                d = s[:, j] - s[:, 0]; m, se = d.mean(), d.std(ddof=1) / len(d) ** .5
                v = "helps" if m < -2 * se else "hurts" if m > 2 * se else "unclear"
                print(f"     b={B[j]:.1f}  penalty={LAM[best[j]]:7.3f}  change={m:+.3f} +- {se:.3f}  {v}")
                rows.append([name, n, B[j], LAM[best[j]], s[:, j].mean(), m, se, v])
    with open("crossover_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "samples", "feedback_b", "best_penalty", "error", "change_vs_no_feedback", "se", "verdict"])
        w.writerows(rows)
    print("\nSaved crossover_results.csv")
