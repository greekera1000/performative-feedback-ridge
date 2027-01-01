"""
Does the paper's own appendix formula already show the reversal?
Lemma C.2, equation (36), in "Optimal Regularization for Performative Learning" holds for feedback
of any size after TWO rounds of retraining.  This script
  1. checks that the recursion used here equals equation (36) when stopped at two rounds,
  2. finds where positive feedback starts to hurt, for different numbers of rounds, in the
     isotropic version of the paper's model (twice as many features as samples, noise 0.2).
Needs: numpy, scipy.   Run:  python rounds_test.py
"""
import numpy as np
from scipy.optimize import brentq

def tau(lam, n, s):
    return brentq(lambda T: T - lam - T * np.sum(s / (s + T)) / n, lam * (1 - 1e-12), lam + s.sum() / n + 1)

def equation_36(lam, n, b, s, th, noise):
    """Written with matrices as in the paper, starting from a zero model.  Excess error."""
    p, T = len(s), tau(lam, n, s); k = p / n
    S, R, D = np.diag(s), np.diag(1 / (s + T)), np.diag(np.broadcast_to(b, p).astype(float))
    size = lambda v: v @ S @ v
    den = p - k * np.trace(S @ S @ R @ R); first = noise + T ** 2 * size(R @ th)
    return (size(R @ S @ D @ R @ S @ th - T * R @ th)
            + k * np.trace(S @ R @ R @ D @ S @ S @ S @ R @ R @ D) * first / den
            + k * np.trace(S @ S @ R @ R) * (noise + T ** 2 * size(R @ (th + D @ R @ S @ th))) / den
            + k ** 2 * T ** 2 * np.trace(S @ S @ R @ R) * np.trace(S @ R @ R @ D @ S @ R @ R @ D) * first / den ** 2)

def recursion(lam, n, b, s, th, noise, rounds):
    T = tau(lam, n, s); h = s / (s + T); w = s * T ** 2 / (s + T) ** 2; r = V = 0 * s
    for _ in range(rounds):
        u, v = th + b * r, b * b * V
        g = (noise + np.sum(w * (u ** 2 + v))) / (1 - np.sum(h ** 2) / n)
        r, V = h * u, h ** 2 * v + s / (s + T) ** 2 * g / n
    return np.sum(s * ((r - th) ** 2 + V))

if __name__ == "__main__":
    rng = np.random.default_rng(0); gap = 0
    for _ in range(50):
        s, th = rng.exponential(size=30) + .1, rng.normal(size=30) / 5
        a = (rng.uniform(.05, 2), 18, rng.uniform(-.95, .95, 30), s, th, rng.uniform(0, 1))
        gap = max(gap, abs(equation_36(*a) / recursion(*a, 2) - 1))
    print(f"largest relative difference from equation (36), 50 random cases: {gap:.1e}")
    p, n = 400, 200; s = np.ones(p); th = np.r_[np.full(p // 2, (p // 2) ** -.5), np.zeros(p // 2)]
    useful = np.r_[np.ones(p // 2), np.zeros(p // 2)]; L = np.geomspace(1e-3, 20, 250)
    for rounds in (2, 3, 5, 60):
        best = lambda b: min(recursion(l, n, b * useful, s, th, .04, rounds) for l in L)
        z = best(0); print(f"{rounds:3d} rounds: feedback starts to hurt at b = {brentq(lambda b: best(b) - z, .05, .95):.3f}")
