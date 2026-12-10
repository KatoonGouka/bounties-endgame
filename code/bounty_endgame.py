"""PKO bounty x Ferguson endgame: numerical verification.

Model A ("trap game", one street): pot P=1. I (covers II) holds VALUE w.p. p (beats catcher,
loses to nuts) or AIR w.p. 1-p (loses to everything). II holds NUTS w.p. nu (always calls)
or a bluff-CATCHER w.p. 1-nu (beats air, loses to value). I checks or bets b in a grid
(incl. all-in S). II calls/folds, no raises. If b==S and II calls and loses, I gets bounty beta.
lam = fraction of beta counted as a loss by II (lam=1 -> zero-sum, solvable by LP).

The active one-street examples compare the smaller trap-game optimum with a shove.
The two sizes tie at the break-even bounty. Conditional call and bluff probabilities
below assume zero bluff gain and sufficient air at the chosen size. The two-round
examples illustrate geometric sizing in the feasible regime of Theorem 2.
"""
import numpy as np
from scipy.optimize import linprog
from common import G0, bstar, beta_star as threshold

P = 1.0


def solve_seqform(A, E, e, F, f):
    """max_x min_y x^T A y, Ex=e, Fy=f, x,y>=0. Returns value, x."""
    nx, ny = A.shape
    nv = F.shape[0]
    # vars: x (nx), v (nv). maximize f^T v  s.t. F^T v - A^T x <= 0, E x = e
    c = np.concatenate([np.zeros(nx), -f])
    A_ub = np.hstack([-A.T, F.T])
    b_ub = np.zeros(ny)
    A_eq = np.hstack([E, np.zeros((E.shape[0], nv))])
    bounds = [(0, None)] * nx + [(None, None)] * nv
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    return -r.fun, r.x[:nx]


# ---------------- Model A -----------------
def model_A_payoffs(b, S, beta, lam, hI, hII, call):
    """returns (u_I, u_II) net from the pot (II's 'pot share' = P - u_I when no bounty)."""
    allin = b == S
    if not call:
        return P, 0.0
    if hII == "N":
        return -b, P + b  # I loses bet; II wins pot + b
    # catcher
    if hI == "V":
        bon = beta if allin else 0.0
        return P + b + bon, -b - lam * bon
    return -b, P + b


def model_A_lp(p, nu, sizes, S, beta):
    """zero-sum version (lam=1). I sequences: for h in (V,A): [check, bet_j...]."""
    k = len(sizes)
    nx = 2 * (k + 1)
    # II sequences: for t in (N,C), j: call, fold
    ny = 2 * k * 2
    A = np.zeros((nx, ny))
    probs_I = {"V": p, "A": 1 - p}
    probs_II = {"N": nu, "C": 1 - nu}
    for hi, h in enumerate("VA"):
        # check: payoff vs any II (II has no action; put it on the 'empty' sequence via
        # normalisation trick: spread over call/fold of j=0 of both types equally? simpler:
        # add constant via a dummy II sequence). We use the empty-sequence column below.
        for j, b in enumerate(sizes):
            for ti, t in enumerate("NC"):
                for ci, call in enumerate((True, False)):
                    uI, _ = model_A_payoffs(b, S, beta, 1.0, h, t, call)
                    col = (ti * k + j) * 2 + ci
                    A[hi * (k + 1) + 1 + j, col] += probs_I[h] * probs_II[t] * uI
    # empty II sequence column for check payoffs
    A = np.hstack([A, np.zeros((nx, 1))])
    A[0 * (k + 1), -1] = p * (1 - nu) * P  # value checks: wins vs catcher
    A[1 * (k + 1), -1] = 0.0
    # constraints
    E = np.zeros((2, nx)); e = np.ones(2)
    for hi in range(2):
        E[hi, hi * (k + 1):(hi + 1) * (k + 1)] = 1
    ny2 = ny + 1
    F = np.zeros((1 + 2 * k, ny2)); f = np.zeros(1 + 2 * k)
    F[0, -1] = 1; f[0] = 1
    for ti in range(2):
        for j in range(k):
            row = 1 + ti * k + j
            F[row, (ti * k + j) * 2] = 1; F[row, (ti * k + j) * 2 + 1] = 1
            F[row, -1] = -1
    v, x = solve_seqform(A, E, e, F, f)
    return v, x.reshape(2, k + 1)


def beta_star(S, nu):
    return threshold(nu, S)


def closed_value(p, nu, S, beta):
    best = min(bstar(nu), S)
    gain = G0(best, nu)
    collect = max(0.0, (1 - nu - nu * S) / (1 + S))
    shove_gain = -nu * S + collect * (S + beta)
    if best == S or shove_gain >= gain:
        return p * ((1 - nu) * P + shove_gain), "all-in"
    return p * ((1 - nu) * P + gain), ("check" if best == 0 else f"b*={best:.3f}")


def check_nash_nonzero(p, nu, sizes, S, beta, lam=0.0):
    """Verify the closed-form profile is a Nash eq. of the NON-zero-sum game (lam=0)."""
    y = lambda bb: max(0.0, (1 - nu - nu * bb) / ((1 - nu) * (1 + bb)))
    gains = [-nu * b + (1 - nu) * y(b) * (b + (beta if b == S else 0)) for b in sizes]
    jopt = int(np.argmax(gains)); b = sizes[jopt]
    allin = b == S
    q_air_bet = p / (1 - p) * (b + (lam * beta if allin else 0)) / (1 + b)
    assert 0 <= q_air_bet <= 1
    # I's best response vs II's y(.)
    def EV_I(h, jj):
        if jj is None:
            return (1 - nu) * P if h == "V" else 0.0
        bb = sizes[jj]
        tot = 0
        for t, pt in (("N", nu), ("C", 1 - nu)):
            yc = 1.0 if t == "N" else y(bb)
            for call, pc in ((True, yc), (False, 1 - yc)):
                tot += pt * pc * model_A_payoffs(bb, S, beta, lam, h, t, call)[0]
        return tot
    evV = [EV_I("V", jj) for jj in range(len(sizes))] + [EV_I("V", None)]
    evA = [EV_I("A", jj) for jj in range(len(sizes))] + [EV_I("A", None)]
    okI = abs(max(evV) - evV[jopt]) < 1e-9 and abs(max(evA) - 0.0) < 1e-9
    # II catcher's indifference at used size
    qv = p / (p + (1 - p) * q_air_bet)
    callEV = qv * model_A_payoffs(b, S, beta, lam, "V", "C", True)[1] + (1 - qv) * (P + b)
    okII = abs(callEV - 0.0) < 1e-9
    val = p * evV[jopt]
    return okI, okII, b, val, q_air_bet


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print("Appendix thresholds, closed form and 400,000-point size search")
    for pot, traps, stack in [(1, .05, 4), (1, .1, 3), (1, .02, 6), (2, .05, 8)]:
        grid = np.linspace(0, stack, 400_000, endpoint=False)
        collect = ((1 - traps) * pot - traps * stack) / (pot + stack)
        grid_threshold = (G0(grid, traps, pot).max() - G0(stack, traps, pot)) / collect
        exact = threshold(traps, stack, pot)
        np.testing.assert_allclose(grid_threshold, exact, atol=1e-9, rtol=0)
        print(f"P={pot} nu={traps} S={stack}: formula={exact:.6f}, grid={grid_threshold:.6f}")
    print("=== Model A: interior optimum without bounty ===")
    for nu in (0.02, 0.05, 0.125, 0.2):
        grid = np.linspace(0.01, 6, 1200)
        bnum = grid[np.argmax(G0(grid, nu))]
        print(f"nu={nu}: b* numeric={bnum:.3f} closed={1/np.sqrt(2*nu)-1:.3f}; "
              f"G0max numeric={G0(bnum,nu):.5f} closed={(1-np.sqrt(2*nu))**2:.5f}")
    print("\n=== Model A: LP (zero-sum, lam=1) vs closed form, S=2.5, nu=0.05, p=0.25 ===")
    nu, p, S = 0.05, 0.25, float(__import__("sys").argv[1]) if len(__import__("sys").argv)>1 else 2.5
    bs = 1 / np.sqrt(2 * nu) - 1
    sizes = sorted(set(list(np.linspace(S / 25, S, 25)) + [min(bs, S), S]))
    print(f"b*={bs:.4f}, beta*={beta_star(S, nu):.4f}")
    for beta in (0.0, 0.2, max(0,beta_star(S, nu) - 0.02), beta_star(S, nu) + 0.02, 1.0, 3.0):
        v, x = model_A_lp(p, nu, sizes, S, beta)
        vc, choice = closed_value(p, nu, S, beta)
        jv = np.argmax(x[0, 1:]); used = sizes[jv]
        okI, okII, bn, valn, qa = check_nash_nonzero(p, nu, sizes, S, beta, lam=0.0)
        print(f"beta={beta:.3f}: LP value={v:.6f} closed={vc:.6f} ({choice}); LP value-bet size={used:.3f};"
              f" air bets all-in prob(LP)={x[1,1+sizes.index(S)]:.4f} | nonzero-sum Nash check I:{okI} II:{okII}"
              f" size={bn:.3f} air-bet prob={qa:.4f}")
    print("\n=== Model A: discontinuity of bluff frequency at all-in (zero-sum lam=1, beta=0.6) ===")
    beta = 0.6
    for b in (S - 0.05, S):
        v, x = model_A_lp(p, nu, [b], S, beta)
        print(f"only size {b}: value={v:.6f}  P(air bets)={x[1,1]:.4f}  closed x={p/(1-p)*(b+(beta if b==S else 0))/(1+b):.4f}")

    # ---------------- Model B: Ferguson two street, nu=0 -----------------
    print("\n=== Model B: Ferguson 2-street, bounty to coverer, zero-sum LP ===")

    def two_street(p, b1, b2, beta):
        # I seqs per hand h: [empty, chk1, bet1, bet1chk2, bet1bet2] -> use 4 non-empty: idx 0..3
        # II seqs: [empty, c1, f1, c1c2, c1f2]
        S = b1 + b2
        nxh = 4
        A = np.zeros((2 * nxh, 5))
        for hi, (h, ph) in enumerate((("V", p), ("A", 1 - p))):
            w = h == "V"
            o = hi * nxh
            A[o + 0, 0] += ph * (P if w else 0)          # check1 -> showdown
            A[o + 1, 2] += ph * P                        # bet1, fold1
            A[o + 2, 1] += ph * ((P + b1) if w else -b1)  # bet1 call1 check2
            A[o + 3, 4] += ph * (P + b1)                 # bet1 call bet2 fold2
            A[o + 3, 3] += ph * ((P + b1 + b2 + beta) if w else -(b1 + b2))
        E = np.zeros((4, 2 * nxh)); e = np.array([1, 0, 1, 0.])
        for hi in range(2):
            o = hi * nxh
            E[2 * hi, o + 0] = 1; E[2 * hi, o + 1] = 1
            E[2 * hi + 1, o + 1] = -1; E[2 * hi + 1, o + 2] = 1; E[2 * hi + 1, o + 3] = 1
        F = np.zeros((3, 5)); f = np.array([1, 0, 0.])
        F[0, 0] = 1
        F[1, 0] = -1; F[1, 1] = 1; F[1, 2] = 1
        F[2, 1] = -1; F[2, 3] = 1; F[2, 4] = 1
        v, _ = solve_seqform(A, E, e, F, f)
        return v
    p, S = 0.15, 4.0
    r = (np.sqrt(1 + 2 * S) - 1) / 2
    print(f"S={S}, geometric first bet = r*P = {r:.4f}")
    for beta in (0.0, 1.0, 3.0):
        grid = np.linspace(0.05, S - 0.05, 400)
        vals = [two_street(p, b1, S - b1, beta) for b1 in grid]
        j = int(np.argmax(vals))
        print(f"beta={beta}: argmax b1={grid[j]:.4f}  value={vals[j]:.6f}  value(geom)={two_street(p, r, S-r, beta):.6f}"
              f"  predicted bounty increment p*beta/(1+r)^2={p*beta/(1+r)**2:.6f}"
              f"  actual increment={two_street(p, r, S-r, beta)-two_street(p, r, S-r, 0):.6f}")
