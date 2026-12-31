"""
Does helpful feedback turn harmful as it grows?  Tested on 14 real datasets.
No formula is used here: only real rows, retraining and counting.

DATASETS WERE CHOSEN BY A RULE, BEFORE SEEING ANY RESULT:
  PMLB benchmark collection, at least 1000 rows, 30 to 250 features,
  leaving out artificial data and repeats of the same source.
Every dataset is reported, including those where nothing happens.

Always MORE features than samples: samples per round = features / 2.
Real: features and labels.  Simulated: feedback, next labels = y + b * prediction.
Labels that are classes become 1 for the most common class and 0 for the rest.
Verdicts (a difference counts only if it is over 3 standard errors):
  REVERSES    helps when weak, makes the error worse than no feedback when strong
  FADES       helps most at a middle strength, and that benefit shrinks by b = 0.9
  keeps helping / only hurts / unclear

Needs: numpy, internet the first time.
Run:   python many_datasets_test.py
"""
import csv, gzip, os, sys, urllib.request
import numpy as np

REGRESSION = ["201_pol", "294_satellite_image", "4544_GeographicalOriginalofMusic"]
CLASSES = ["chess", "clean2", "coil2000", "connect_4", "dna", "kddcup", "mfeat_factors",
           "optdigits", "spambase", "splice", "texture"]
URL = "https://github.com/EpistasisLab/pmlb/raw/master/datasets/{0}/{0}.tsv.gz"
B = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9])
LAM = np.geomspace(1e-3, 1e3, 37)
ROUNDS, REPS, MAX_ROWS = 40, 400, 10000
HERE = os.path.dirname(os.path.abspath(__file__))

def load(name):
    folder = os.path.join(HERE, "pmlb_data"); os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + ".tsv.gz")
    if not os.path.exists(path):
        data = urllib.request.urlopen(URL.format(name), timeout=120).read()
        gzip.decompress(data)                                   # stops here if the download is broken
        with open(path, "wb") as f: f.write(data)
    with gzip.open(path, "rt") as f:
        head = f.readline().rstrip("\r\n").split("\t"); M = np.loadtxt(f, delimiter="\t")
    k = head.index("target")
    return np.delete(M, k, 1), M[:, k]

def one_class(y):
    v, c = np.unique(y, return_counts=True)
    return (y == v[c.argmax()]).astype(float)

def sources():
    if "--check" in sys.argv:                                   # built-in data, to test the script
        from sklearn.datasets import load_digits, load_breast_cancer, load_diabetes
        from sklearn.preprocessing import PolynomialFeatures
        d = load_digits(); yield "digits (built in)", d.data, one_class(d.target)
        c = load_breast_cancer(); yield "breast cancer (built in)", c.data, c.target.astype(float)
        a = load_diabetes(); yield "diabetes (built in)", PolynomialFeatures(2, include_bias=False).fit_transform(a.data / a.data.std(0)), a.target
        return
    for name in REGRESSION + CLASSES:
        try: X, y = load(name)
        except Exception as e: print(f"\n{name}: COULD NOT LOAD ({e})"); continue
        yield name, X, (y if name in REGRESSION else one_class(y))

def run(X, y, seed=0):
    rng = np.random.default_rng(seed)
    if len(y) > MAX_ROWS:
        i = rng.choice(len(y), MAX_ROWS, replace=False); X, y = X[i], y[i]
    X = X[:, X.std(0) > 0]; N, p = X.shape; n = p // 2
    Z = (X - X.mean(0)) / X.std(0); t = (y - y.mean()) / y.std()
    res = t - Z @ np.linalg.lstsq(Z, t, rcond=None)[0]
    noise = (res ** 2).sum() / (N - p - 1)                      # share a linear model cannot explain
    bb, ll = np.repeat(B, len(LAM)), np.tile(LAM, len(B)); E = np.zeros((REPS, len(bb)))
    for r in range(REPS):
        ix = rng.permutation(N); te, tr = ix[:N // 2], ix[N // 2:]
        sd = X[tr].std(0); sd[sd == 0] = 1
        Z = np.clip((X - X[tr].mean(0)) / sd, -5, 5); t = (y - y[tr].mean()) / y[tr].std()
        S, c, v = Z[te].T @ Z[te] / len(te), Z[te].T @ t[te] / len(te), (t[te] ** 2).mean()
        th = np.zeros((p, len(bb)))
        for _ in range(ROUNDS):
            i = rng.choice(tr, n, replace=False); A = Z[i]
            lab = t[i][:, None] + bb * (A @ th)
            w, U = np.linalg.eigh(A @ A.T / n)
            th = A.T @ (U @ ((U.T @ lab) / (np.maximum(w, 0)[:, None] + ll))) / n
        E[r] = (th * (S @ th)).sum(0) - 2 * c @ th + v
    E = E.reshape(REPS, len(B), len(LAM)); T = np.zeros((REPS, len(B))); h = REPS // 2
    for a, b in ((slice(0, h), slice(h, REPS)), (slice(h, REPS), slice(0, h))):
        T[b] = E[b][:, np.arange(len(B)), E[a].mean(0).argmin(1)]   # choose penalty on one half, score the other
    D = T - T[:, :1]
    F = np.zeros(REPS)                                          # error at b=0.9 minus error at the best b
    for a, b in ((slice(0, h), slice(h, REPS)), (slice(h, REPS), slice(0, h))):
        F[b] = T[b, -1] - T[b, T[a].mean(0).argmin()]
    fade = F.mean() > 3 * F.std(ddof=1) / REPS ** .5
    return N, p, n, noise, T.mean(0), D.mean(0), D.std(0, ddof=1) / REPS ** .5, fade

def verdict(m, se, fade):
    helps = [j for j in range(1, len(B)) if m[j] < -3 * se[j]]
    hurts = [j for j in range(1, len(B)) if m[j] > 3 * se[j]]
    if helps and hurts and min(helps) < max(hurts):
        for j in range(len(B) - 1, 0, -1):
            if m[j - 1] <= 0 < m[j]: break
        x = B[j - 1] + (B[j] - B[j - 1]) * m[j - 1] / (m[j - 1] - m[j])
        return "REVERSES", f"{x:.2f}"
    if helps: return ("FADES" if fade else "keeps helping"), ""
    return ("only hurts" if hurts else "unclear"), ""

if __name__ == "__main__":
    rows, summary = [], []
    for name, X, y in sources():
        N, p, n, noise, err, m, se, fade = run(X, y); v, x = verdict(m, se, fade)
        print(f"\n{name}: {p} features, {n} samples per round, noise {noise:.2f}, error without feedback {err[0]:.3f}")
        print("   b      " + "".join(f"{b:8.1f}" for b in B[1:]))
        print("   change " + "".join(f"{a:+8.4f}" for a in m[1:]))
        print("   +-     " + "".join(f"{a:8.4f}" for a in se[1:]))
        print(f"   ==> {v}" + (f" at about b = {x}" if x else ""), flush=True)
        summary.append((noise, name, v, x))
        rows += [[name, N, p, n, noise, b, e, a, s, v, x] for b, e, a, s in zip(B, err, m, se)]
        with open(os.path.join(HERE, "many_datasets_results.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow("dataset rows features samples noise b error change change_se verdict reversal_b".split()); w.writerows(rows)
    if summary: print("\nSUMMARY, from least to most noise")
    for noise, name, v, x in sorted(summary): print(f"   noise {noise:.2f}  {name:36s} {v} {x}")
