"""
Big-data version: is the predicted flip point right when there are plenty of rows?

Downloads two public datasets the first time (internet needed):
  California housing : 20,640 rows      Forest cover : 581,012 rows
Needs: numpy, scipy, scikit-learn.  Keep predict_flip.py in the same folder.
Run:  python big_data_test.py
"""
import sys
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, QuantileTransformer
from predict_flip import ingredients, flip

B = np.array([0.0, 0.1, 0.3, 0.6, 0.9])
LAM = np.geomspace(1e-3, 1e2, 31)
SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
ROUNDS, REPS = 50, 40

def features(X, degree):
    # even out extreme values, then add products of features
    q = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)
    Z = np.clip(q.fit_transform(X), -3, 3)
    return PolynomialFeatures(degree, include_bias=False).fit_transform(Z).astype(np.float64)

def datasets():
    if "--fake" in sys.argv:                     # made-up data, only to test the script
        r = np.random.default_rng(0)
        for name, N, d, deg in [("fake housing", 20640, 8, 3), ("fake forest", 200000, 10, 2)]:
            X = r.normal(size=(N, d)) @ r.normal(size=(d, d))
            y = np.tanh(X[:, 0]) + 0.3 * X[:, 1] * X[:, 2] + r.normal(size=N)
            yield name, features(X, deg), y
        return
    from sklearn.datasets import fetch_california_housing, fetch_covtype
    h = fetch_california_housing()
    yield "California housing (price)", features(h.data, 3), h.target
    c = fetch_covtype()
    yield "Forest cover (type 2 or not)", features(c.data[:, :10], 2), (c.target == 2).astype(float)

def measure(X, y, seed=0):
    rng = np.random.default_rng(seed)
    N, p = X.shape; ix = rng.permutation(N); te, tr = ix[:N // 2], ix[N // 2:]
    Z, t = (X - X[tr].mean(0)) / X[tr].std(0), (y - y[tr].mean()) / y[tr].std()
    S, c, v = Z[te].T @ Z[te] / len(te), Z[te].T @ t[te] / len(te), (t[te] ** 2).mean()
    bb, ll = np.repeat(B, len(LAM)), np.tile(LAM, len(B))
    sizes = [n for n in SIZES if n <= len(tr) // 5]; gaps = []
    for n in sizes:
        E = np.zeros((REPS, len(B), len(LAM)))
        for r in range(REPS):
            th = np.zeros((p, len(bb)))
            for _ in range(ROUNDS):
                i = rng.integers(0, len(tr), n); A, yy = Z[tr[i]], t[tr[i]]
                w, V = np.linalg.eigh(A.T @ A / n); w = np.maximum(w, 0)[:, None]
                th = V @ (((V.T @ (A.T @ yy / n))[:, None] + bb * w * (V.T @ th)) / (w + ll))
            E[r] = ((th * (S @ th)).sum(0) - 2 * c @ th + v).reshape(len(B), -1)
        k = np.arange(len(B))
        a, b = E[::2], E[1::2]                   # choose penalty on half, score on the other
        s = (b.mean(0)[k, a.mean(0).argmin(1)] + a.mean(0)[k, b.mean(0).argmin(1)]) / 2
        gaps.append(s - s[0]); print(f"    n={n} done", flush=True)
    return sizes, np.array(gaps)

def crossing(sizes, g):
    for i in range(len(sizes) - 2, -1, -1):
        if g[i] < 0 <= g[i + 1]:
            f = g[i] / (g[i] - g[i + 1])
            return f"{np.exp(np.log(sizes[i]) + f * np.log(sizes[i + 1] / sizes[i])):.0f}"
    return f"above {sizes[-1]}" if g[-1] < 0 else f"below {sizes[0]}"

if __name__ == "__main__":
    for name, X, y in datasets():
        print(f"\n{name}: {X.shape[0]} rows, {X.shape[1]} features", flush=True)
        P = ingredients(X, y); sizes, G = measure(X, y)
        for j in range(1, len(B)):
            try: pred = f"{flip(B[j], P):.0f}"
            except ValueError: pred = "outside 8-3000"
            print(f"  b={B[j]:.1f}  formula: {pred:>14}   measured: {crossing(sizes, G[:, j]):>10}")
