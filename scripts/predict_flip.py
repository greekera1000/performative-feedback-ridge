"""
Predict the sample size where feedback turns from helpful to harmful.
Uses a formula only: no retraining is simulated.
Needs: numpy, scipy, scikit-learn.   Run:  python predict_flip.py
"""
import numpy as np
from scipy.optimize import brentq
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.preprocessing import PolynomialFeatures

def ingredients(X, y):
    """s = strength of each feature direction, th = true signal, noise = noise variance."""
    Z, t = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
    N = len(t)
    s, V = np.linalg.eigh(Z.T @ Z / N)
    keep = s > 1e-10
    s, V = s[keep], V[:, keep]
    th = V.T @ (Z.T @ t / N) / s
    noise = ((t - Z @ (V @ th)) ** 2).sum() / (N - len(s) - 1)
    return s, th, noise

def error(lam, n, b, s, th, noise):
    """Test error after endless retraining: penalty lam, n samples, feedback b."""
    # 1. effective penalty T: small samples act like extra penalty
    T = brentq(lambda T: T - lam - T * np.sum(s / (s + T)) / n,
               lam * (1 - 1e-12), lam + s.sum() / n + 1)
    # 2. h = share of each direction the model learns (0 = nothing, 1 = all)
    h = s / (s + T)
    # 3. average model once the loop settles: r = h * (th + b * r)
    r = h * th / (1 - b * h)
    # 4. random wobble from small samples, also recycled by the loop
    c = s / (s + T) ** 2 / n / (1 - b * b * h * h)
    w = s * T * T / (s + T) ** 2
    g = (noise + np.sum(w * (th + b * r) ** 2)) / (1 - np.sum(h * h) / n - b * b * np.sum(w * c))
    # 5. total = noise + systematic error + wobble
    return noise + np.sum(s * (r - th) ** 2) + np.sum(s * c) * g

PENALTIES = np.geomspace(1e-4, 3e2, 220)
def best_error(n, b, P):
    return min(error(l, n, b, *P) for l in PENALTIES)

def flip(b, P):
    gap = lambda x: best_error(np.exp(x), b, P) - best_error(np.exp(x), 0, P)
    return np.exp(brentq(gap, np.log(8), np.log(3000), xtol=1e-3))

if __name__ == "__main__":
    d, c = load_diabetes(), load_breast_cancer()
    Xd = PolynomialFeatures(2, include_bias=False).fit_transform(d.data / d.data.std(0))
    for name, X, y in [("diabetes", Xd, d.target), ("breast cancer", c.data, c.target.astype(float))]:
        P = ingredients(X, y)
        print(f"\n{name}: noise variance {P[2]:.2f}")
        for b in (0.1, 0.3, 0.6, 0.9):
            print(f"  b={b:.1f}  feedback starts to hurt at about n={flip(b, P):.0f}")
