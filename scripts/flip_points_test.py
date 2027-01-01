"""
Makes results/flip_points.csv: the sample size where feedback turns from helpful to
harmful, predicted by the formula and measured two ways, on diabetes and breast cancer.
  gauss : random features with the same correlations as the real ones
  real  : the real rows (large samples reuse many of the same people)
Intervals are 95% bootstrap intervals over 200 repeats.  inf = no flip up to the
largest size tried; 0 = already not helping at the smallest size tried.
Needs: numpy, scipy, scikit-learn.   Run:  python flip_points_test.py   (a few minutes)
"""
import csv, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import brentq
from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.preprocessing import PolynomialFeatures
B=np.array([0,.1,.2,.3,.45,.6,.75,.9]); LAM=np.geomspace(1e-3,1e2,31); ROUNDS,REPS=50,200
def data(k):
    if k=="diabetes":
        d=load_diabetes(); return PolynomialFeatures(2,include_bias=False).fit_transform(d.data/d.data.std(0)),d.target
    c=load_breast_cancer(); return c.data,c.target.astype(float)
def plug(k):
    X,y=data(k); Z=(X-X.mean(0))/X.std(0); t=(y-y.mean())/y.std(); N,p=Z.shape
    s,V=np.linalg.eigh(Z.T@Z/N); s=np.maximum(s,0); ok=s>1e-10; s,V=s[ok],V[:,ok]
    th=V.T@(Z.T@t/N)/s; sig2=((t-Z@(V@th))**2).sum()/(N-ok.sum()-1)
    return s,th,sig2
def theory(lam,n,b,s,th,sig2):
    f=lambda T:T-lam-T*np.sum(s/(s+T))/n
    T=brentq(f,lam*(1-1e-12),lam+s.sum()/n+1)
    h=s/(s+T); ub=th/(1-b*h); r=h*ub
    c=(s/(s+T)**2/n)/(1-b*b*h*h); w=s*T*T/(s+T)**2
    g2=(sig2+np.sum(w*ub**2))/(1-np.sum(h*h)/n-b*b*np.sum(w*c))
    return sig2+np.sum(s*((r-th)**2+c*g2))
LF=np.geomspace(1e-4,3e2,220)
def tuned(n,b,P): return min(theory(l,n,b,*P) for l in LF)
def job(a):
    k,mode,n=a; rng=np.random.default_rng([n,mode=="real",k=="diabetes"]); s,ths,sig2=plug(k)
    X,y=data(k); N=len(y); bb,ll=np.repeat(B,len(LAM)),np.tile(LAM,len(B)); E=np.zeros((REPS,len(bb)))
    for r in range(REPS):
        if mode=="real":
            ix=rng.permutation(N); te,tr=ix[:N//3],ix[N//3:]
            Z=(X-X[tr].mean(0))/X[tr].std(0); t=(y-y[tr].mean())/y[tr].std()
        p=X.shape[1] if mode=="real" else len(s); q=np.zeros((p,len(bb)))
        for _ in range(ROUNDS):
            if mode=="real": i=rng.choice(tr,n,replace=False); A,yy=Z[i],t[i]
            else: A=rng.normal(size=(n,p))*np.sqrt(s); yy=A@ths+np.sqrt(sig2)*rng.normal(size=n)
            w,V=np.linalg.eigh(A.T@A/n); w=np.maximum(w,0)[:,None]
            q=V@(((V.T@(A.T@yy/n))[:,None]+bb*w*(V.T@q))/(w+ll))
        E[r]=((Z[te]@q-t[te][:,None])**2).mean(0) if mode=="real" else sig2+(s[:,None]*(q-ths[:,None])**2).sum(0)
    return a,E.reshape(REPS,len(B),len(LAM))

SIZES = {"gauss": (8,12,16,24,32,48,64,96,128,192,256,384), "real": (8,12,16,24,32,48,64,96,128,192,256)}

def curve(E, idx):
    """Change in error from feedback; penalty chosen on one half, scored on the other."""
    a, b = E[idx[::2]], E[idx[1::2]]; J = np.arange(len(B))
    s = (b.mean(0)[J, a.mean(0).argmin(1)] + a.mean(0)[J, b.mean(0).argmin(1)]) / 2
    return s - s[0]

def cross(ns, d):
    j = [i for i in range(len(ns) - 1) if d[i] < 0 <= d[i + 1]]
    if not j: return np.inf if d[-1] < 0 else 0
    i = j[-1]; return float(np.exp(np.interp(0, [d[i], d[i + 1]], np.log([ns[i], ns[i + 1]]))))

if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(k, m, n) for k in ("diabetes", "breast") for m in SIZES for n in SIZES[m]]; R = {}
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for a, E in pool.imap_unordered(job, jobs): R[a] = E; print("done", *a, flush=True)
    rng = np.random.default_rng(0); rows = []; Ns = np.geomspace(4, 3000, 60)
    for k in ("diabetes", "breast"):
        P = plug(k); R0 = np.array([tuned(n, 0, P) for n in Ns])
        pred = [cross(Ns, np.array([tuned(n, b, P) for n in Ns]) - R0) for b in B[1:]]
        for m in SIZES:
            Es = [R[k, m, n] for n in SIZES[m]]; full = np.array([curve(E, np.arange(REPS)) for E in Es])
            boot = np.array([[curve(E, rng.integers(0, REPS, REPS)) for E in Es] for _ in range(300)])
            for j in range(1, len(B)):
                c = [cross(SIZES[m], boot[q, :, j]) for q in range(300)]; lo, hi = np.quantile(c, [.025, .975], method="nearest")
                got = cross(SIZES[m], full[:, j]); rows.append([k, m, B[j], pred[j - 1], got, lo, hi, got / pred[j - 1]])
                print(f"{k:9s}{m:6s} b={B[j]:.2f}  formula {pred[j-1]:6.0f}   measured {got:6.0f}  ({lo:.0f} to {hi:.0f})")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flip_points.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow("dataset measured_on b predicted_n measured_n ci_low ci_high ratio".split()); w.writerows(rows)
