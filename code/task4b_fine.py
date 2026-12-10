"""Task 4 (finer): per-hand switching points vs beta; compare Model B with polar beta*(nu_eff)."""
import numpy as np
from task4_continuous import solve
from common import bstar, beta_star

S = 4.0
sizes = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, S])
betas = np.union1d(np.round(np.arange(0, 6.01, 0.25), 2), [0.01, 0.10])

def lab(sig_i):
    a = sig_i.argmax()
    return 'chk' if a == 0 else f"{sizes[a-1]:g}"

# ---- Model B (polar, graded) ----
p, nu, M = 0.4, 0.05, 24
th = (np.arange(M) + 2 / 3) / M; sc = (np.arange(M) + 1 / 3) / M
pI = np.concatenate([[1 - p], np.full(M, p / M)])
pII = np.concatenate([[nu], np.full(M, (1 - nu) / M)])
W = np.zeros((M + 1, M + 1))
W[1:, 1:] = (th[:, None] > sc[None, :]).astype(float)
nu_eff = nu + (1 - nu) * (sc[None, :] > th[:, None]).sum(1) / M
print("Model B: p=%.2f nu=%.2f M=%d S=%g" % (p, nu, M, S))
print("top value hands: theta, nu_eff, polar b*, polar beta*")
for i in range(M - 1, M - 7, -1):
    print(f"  {th[i]:.3f}  {nu_eff[i]:.4f}  {bstar(nu_eff[i]):.3f}  {beta_star(nu_eff[i], S):.3f}")
print("beta | all-in/deals | all-in/bets | near[2.5,4) min..max | actions of top 6 value hands (strong->weak) | air all-in prob")
tabB = []
for beta in betas:
    V, sig, nlo, nhi = solve(pI, pII, W, sizes, S, beta, 2.5)
    mass = (pI[:, None] * sig).sum(0)
    acts = [lab(sig[i + 1]) + ('*' if sig[i + 1].max() < 0.999 else '') for i in range(M - 1, M - 7, -1)]
    print(f"{beta:4.2f} | {mass[-1]:.6f} | {mass[-1]/mass[1:].sum():.6f} | {nlo:.6f}..{nhi:.6f} | {' '.join(acts)} | {sig[0,-1]:.4f}")
    tabB.append((beta, mass[-1], nlo, nhi, acts))

# ---- Model A (uniform vs uniform), finer ----
N = 40
pI = np.full(N, 1 / N); pII = np.full(N, 1 / N)
W = (np.arange(N)[:, None] > np.arange(N)[None, :]).astype(float)
print("\nModel A: N=%d" % N)
print("beta | value | all-in/deals | all-in/bets | near[2.5,4) min..max | top 6 hands actions | largest smaller bet")
for beta in betas:
    V, sig, nlo, nhi = solve(pI, pII, W, sizes, S, beta, 2.5)
    mass = (pI[:, None] * sig).sum(0)
    acts = [lab(sig[i]) + ('*' if sig[i].max() < 0.999 else '') for i in range(N - 1, N - 7, -1)]
    used = [sizes[k] for k in range(len(sizes) - 1) if mass[k + 1] > 1e-6]
    print(f"{beta:4.2f} | {V:.5f} | {mass[-1]:.6f} | {mass[-1]/mass[1:].sum():.6f} | {nlo:.9f}..{nhi:.9f} | {' '.join(acts)} | {max(used) if used else None}")
    if beta == 0.01:
        np.testing.assert_allclose([mass[-1], nlo, nhi], [0, 0.04375, 0.04375], atol=1e-6)
