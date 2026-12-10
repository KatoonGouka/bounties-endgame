"""Task 4: robustness with graded hand strengths (zero-sum lam=1), LP over a size grid.
Model A ("Ferguson [0,1] game"): I hand u_i, II hand v_j, both uniform, N levels each, I wins iff u>v.
Model B ("polar + graded catchers"): I = AIR (1-p) or VALUE of strength theta~U (N levels);
          II = NUTS (nu) or CATCHER of strength s~U (N levels); VALUE theta beats catchers s<theta.
I checks or bets b in grid; II calls/folds. Bounty beta if all-in called and I wins.
For each beta we report I's betting mass per size, the optimal value, and (via a second LP over the
optimal face) the min/max mass that can be put on 'near all-in' sizes  b in [b_lo, S)."""
import numpy as np
from scipy.optimize import linprog

P = 1.0


def solve(pI, pII, W, sizes, S, beta, near_lo, extra=None):
    nI, nII, K = len(pI), len(pII), len(sizes)
    allin = sizes == S
    # vars sigma(i,a) a=0..K  then t(j,k)
    ns = nI * (K + 1); nt = nII * K
    def si(i, a): return i * (K + 1) + a
    def ti(j, k): return ns + j * K + k
    nv = ns + nt
    c = np.zeros(nv)
    for i in range(nI):
        c[si(i, 0)] = pI[i] * sum(pII[j] * P * W[i, j] for j in range(nII))
    for j in range(nII):
        for k in range(K):
            c[ti(j, k)] = 1.0
    A_ub, b_ub = [], []
    for j in range(nII):
        for k in range(K):
            b = sizes[k]
            fold = np.zeros(nv); call = np.zeros(nv)
            for i in range(nI):
                fold[si(i, k + 1)] = pI[i] * pII[j] * P
                win = W[i, j]
                call[si(i, k + 1)] = pI[i] * pII[j] * ((P + b + (beta if allin[k] else 0)) if win else -b)
            for row in (fold, call):
                r = -row.copy(); r[ti(j, k)] = 1
                A_ub.append(r); b_ub.append(0)
    A_eq = np.zeros((nI, nv)); b_eq = np.ones(nI)
    for i in range(nI):
        A_eq[i, si(i, 0):si(i, 0) + K + 1] = 1
    bounds = [(0, 1)] * ns + [(None, None)] * nt
    res = linprog(-c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    V = -res.fun
    sig = res.x[:ns].reshape(nI, K + 1)
    # min / max of near-all-in mass over the optimal face
    near = (sizes >= near_lo) & (~allin)
    obj = np.zeros(nv)
    for i in range(nI):
        for k in range(K):
            if near[k]:
                obj[si(i, k + 1)] = pI[i]
    A2 = np.vstack([np.array(A_ub), -c[None, :]]); b2 = np.concatenate([b_ub, [-(V - 1e-9)]])
    lo = linprog(obj, A_ub=A2, b_ub=b2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    hi = linprog(-obj, A_ub=A2, b_ub=b2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    for result in (lo, hi):
        if not result.success:
            raise RuntimeError(result.message)
    return V, sig, lo.fun, -hi.fun


def report(name, pI, pII, W, labels, sizes, S, betas, near_lo):
    print(f"\n===== {name}  sizes={list(sizes)}  near-all-in band = [{near_lo}, {S})")
    print("beta  | value    | mass on each size (fraction of I's hands)                 | allin | near-band min..max | weakest hand all-in")
    rows = []
    for beta in betas:
        V, sig, nlo, nhi = solve(pI, pII, W, sizes, S, beta, near_lo)
        mass = (pI[:, None] * sig).sum(0)
        ai = sig[:, -1]
        idx = np.where(ai > 1e-6)[0]
        weakest = labels[idx.min()] if len(idx) else None
        print(f"{beta:5.2f} | {V:.5f} | " + " ".join(f"{m:.3f}" for m in mass) +
              f" | {mass[-1]:.3f} | {nlo:.4f}..{nhi:.4f} | {weakest}")
        rows.append((beta, V, mass, nlo, nhi, weakest, sig))
    return rows


if __name__ == '__main__':
    S = 4.0
    sizes = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, S])
    betas = [0, 0.25, 0.5, 1.0, 2.0, 4.0]
    # Model A
    N = 20
    pI = np.full(N, 1 / N); pII = np.full(N, 1 / N)
    W = np.array([[1 if i > j else 0 for j in range(N)] for i in range(N)])   # defender wins equal indices
    labels = [round((i + 0.5) / N, 3) for i in range(N)]
    rowsA = report("Model A: uniform vs uniform, N=20", pI, pII, W, labels, sizes, S, betas, near_lo=2.5)
    # per-hand detail for beta = 0 and 1
    for beta, V, mass, nlo, nhi, weakest, sig in rowsA:
        if beta in (0, 1.0, 4.0):
            print(f"  beta={beta}: per-hand modal action (u: size):",
                  ", ".join(f"{labels[i]}:{('chk' if sig[i].argmax()==0 else sizes[sig[i].argmax()-1])}" for i in range(N)))
    # Model B
    p, nu, M = 0.4, 0.05, 16
    th = (np.arange(M) + 2 / 3) / M; sc = (np.arange(M) + 1 / 3) / M
    pI = np.concatenate([[1 - p], np.full(M, p / M)])
    pII = np.concatenate([[nu], np.full(M, (1 - nu) / M)])
    W = np.zeros((M + 1, M + 1))
    for i in range(M):
        for j in range(M):
            W[i + 1, j + 1] = 1 if th[i] > sc[j] else 0
    labels = ['air'] + [round(t, 3) for t in th]
    rowsB = report(f"Model B: polar, p={p}, nu={nu}, graded value theta & catcher s, M={M}", pI, pII, W, labels,
                   sizes, S, betas, near_lo=2.5)
    for beta, V, mass, nlo, nhi, weakest, sig in rowsB:
        if beta in (0, 0.5, 2.0):
            print(f"  beta={beta}: value-hand modal action:",
                  ", ".join(f"{labels[i]}:{('chk' if sig[i].argmax()==0 else sizes[sig[i].argmax()-1])}" for i in range(1, M + 1)))
    np.save('task4_rows.npy', np.array([(r[0], r[1], r[3], r[4]) for r in rowsA + rowsB]))
