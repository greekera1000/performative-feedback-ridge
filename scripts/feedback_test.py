"""
Does strong feedback change the best ridge penalty on REAL data?

Real:      the features X and the original labels y.
Simulated: the feedback. After each round people react to the deployed model
           theta, so the next labels are  y + b * (X @ theta).
Scored on: held-out rows with the ORIGINAL labels (error 1.0 = predict the mean).
Needs: numpy, scikit-learn.   Run:  python feedback_test.py
"""
import csv
import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.preprocessing import PolynomialFeatures

B = np.array([-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9])   # feedback strength
LAM = np.geomspace(1e-3, 1e3, 49)                      # penalties to try
ROUNDS, REPS = 20, 400

def datasets():
    d = load_diabetes()
    X = PolynomialFeatures(2, include_bias=False).fit_transform(d.data / d.data.std(0))
    yield "diabetes (disease progression)", X, d.target, 32
    c = load_breast_cancer()
    yield "breast cancer (tumour label)", c.data, c.target.astype(float), 15

def run(X, y, n, seed=0):
    rng = np.random.default_rng(seed)
    N, p = X.shape
    err = np.zeros((REPS, len(B), len(LAM)))
    for r in range(REPS):
        idx = rng.permutation(N); te, tr = idx[:N // 3], idx[N // 3:]
        mu, sd, my, sy = X[tr].mean(0), X[tr].std(0), y[tr].mean(), y[tr].std()
        Z, t = (X - mu) / sd, (y - my) / sy
        th = np.zeros((p, len(B), len(LAM)))
        for _ in range(ROUNDS):
            i = rng.choice(tr, n, replace=False)       # new small sample each round
            A = Z[i]
            lab = t[i][:, None, None] + B[None, :, None] * np.einsum("ij,jbl->ibl", A, th)
            w, U = np.linalg.eigh(A @ A.T / n)
            c = np.einsum("ji,jbl->ibl", U, lab) / (np.maximum(w, 0)[:, None, None] + LAM)
            th = np.einsum("ji,jbl->ibl", U.T @ A, c) / n
        pred = np.einsum("ij,jbl->ibl", Z[te], th)
        err[r] = ((pred - t[te][:, None, None]) ** 2).mean(0)
    return err

if __name__ == "__main__":
    rows = []
    for name, X, y, n in datasets():
        err = run(X, y, n)
        pick, score = err[::2], err[1::2]              # choose on half, score on the rest
        best = pick.mean(0).argmin(1); k0 = best[list(B).index(0.0)]
        print(f"\n{name}: {X.shape[1]} features, {n} samples per round")
        for j, b in enumerate(B):
            e1, e0 = score[:, j, best[j]], score[:, j, k0]
            d = e0 - e1; se = d.std(ddof=1) / np.sqrt(len(d))
            rows.append([name, b, LAM[best[j]], e1.mean(), e0.mean(), d.mean(), se])
            print(f"  b={b:+.1f} best penalty={LAM[best[j]]:8.3f} error={e1.mean():.3f}"
                  f" | ignoring feedback={e0.mean():.3f}  gap={d.mean():.3f} +- {se:.3f}")
    with open("feedback_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "feedback_b", "best_penalty", "error_best", "error_ignoring_feedback", "gap", "gap_se"])
        w.writerows(rows)
