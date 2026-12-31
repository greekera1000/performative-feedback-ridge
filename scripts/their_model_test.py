"""
Does positive feedback keep helping when there are MORE features than samples?
Model as in "Optimal Regularization for Performative Learning" (isotropic case):
  p = 2d features, true weights (a, 0) with |a| about 1, y = x.theta* + x.(D theta) + noise,
  D = diag(b on the first half, 0 on the second), fresh data each round,
  scored on the original distribution, best ridge penalty chosen for every b.
Needs: numpy, scipy.   Run:  python their_model_test.py
"""
import csv
import numpy as np
from scipy.optimize import brentq

P_, N_ = 400, 200                        # features, samples per round
B = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9])
SIGMA = [0.2, 0.7]
LAM = np.geomspace(0.01, 10, 31)
ROUNDS, REPS = 40, 100

def formula(lam, b, sigma, kappa=2.0):
    """Excess error after endless retraining, large-size limit."""
    T = brentq(lambda T: T - lam - kappa * T / (1 + T), lam * (1 - 1e-12), lam + kappa + 1)
    h = 1 / (1 + T)
    bb = np.array([b, 0.0]); a2 = np.array([1.0, 0.0])      # per half: feedback, signal energy
    u = 1 / (1 - bb * h)                                    # effective signal multiplier
    c = kappa * h * h / 2 / (1 - bb ** 2 * h * h)           # each half holds p/2 directions
    w = (T * h) ** 2
    g = (sigma ** 2 + np.sum(w * a2 * u ** 2)) / (1 - kappa * h * h - np.sum(bb ** 2 * w * c))
    return np.sum(a2 * (h * u - 1) ** 2) + np.sum(c) * g

def best_formula(b, sigma):
    return min(formula(l, b, sigma) for l in np.geomspace(1e-4, 50, 600))

def simulate(seed=0):
    rng = np.random.default_rng(seed)
    sg, bb, ll = [v.ravel() for v in np.meshgrid(SIGMA, B, LAM, indexing="ij")]
    d = P_ // 2; out = np.zeros((REPS, len(sg)))
    for r in range(REPS):
        ts = np.zeros((P_, 1)); ts[:d, 0] = rng.normal(size=d) / d ** .5
        th = np.zeros((P_, len(sg)))
        for _ in range(ROUNDS):
            X = rng.normal(size=(N_, P_)); e = rng.normal(size=(N_, 1))
            y = X @ ts + (X[:, :d] @ th[:d]) * bb + sg * e
            w, U = np.linalg.eigh(X @ X.T / N_)
            th = X.T @ (U @ ((U.T @ y) / (np.maximum(w, 0)[:, None] + ll))) / N_
        out[r] = ((th - ts) ** 2).sum(0)
    return out.reshape(REPS, len(SIGMA), len(B), len(LAM))

if __name__ == "__main__":
    E = simulate(); rows = []; half = REPS // 2
    for i, s in enumerate(SIGMA):
        print(f"\nnoise sigma={s}: {P_} features, {N_} samples")
        S = np.zeros((REPS, len(B)))                        # choose penalty on one half, score the other
        for A, C in ((slice(0, half), slice(half, REPS)), (slice(half, REPS), slice(0, half))):
            k = E[A, i].mean(0).argmin(1)
            S[C] = E[C, i][:, np.arange(len(B)), k]
        f0 = best_formula(0, s)
        for j, b in enumerate(B):
            D = S[:, j] - S[:, 0]; se = D.std(ddof=1) / REPS ** .5; f = best_formula(b, s)
            v = "-" if b == 0 else "helps" if D.mean() < -2 * se else "hurts" if D.mean() > 2 * se else "unclear"
            print(f"  b={b:.2f} error={S[:, j].mean():.3f} (formula {f:.3f})  change={D.mean():+.4f} +- {se:.4f} (formula {f - f0:+.4f})  {v}")
            rows.append([s, b, S[:, j].mean(), f, D.mean(), se, f - f0, v])
    with open("their_model_results.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("sigma b error formula_error change change_se formula_change verdict".split()); w.writerows(rows)
