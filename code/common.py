"""Shared tools: polar one-street bounty game G(beta) and a MILP Nash-equilibrium finder.

Game: pot P. I = VALUE (prob p) or AIR. II = NUTS (prob nu, always calls - strictly dominant)
or CATCHER. I checks or bets b from a grid; II calls/folds. If b == S (all-in), CATCHER calls and
I holds VALUE: II eliminated, I gains beta, II loses lam*beta in addition to chips.
Payoffs are measured as I's take from the pot (check: VALUE vs CATCHER = P, otherwise 0),
II's payoff = -(I's chips) - lam*beta*[elimination].
"""
import itertools
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


# ---------------------------------------------------------------- MILP Nash finder (bimatrix)
def nash_milp(A, B, objective=None, sense=-1, tol_int=1e-9):
    """Sandholm-Gilpin-Conitzer (2005) MILP. A,B: m x n payoff matrices (row player, column).
    objective: function(nvars layout) -> coefficient vector over [s,t,vA,vB]; sense=-1 maximise.
    Returns dict with s,t,vA,vB or None if infeasible."""
    m, n = A.shape
    UA = A.max() - A.min() + 1e-9
    UB = B.max() - B.min() + 1e-9
    # variable layout: s(m) t(n) vA vB rs(m) rt(n) zs(m) zt(n)
    N = m + n + 2 + m + n + m + n
    iS, iT, iVA, iVB = 0, m, m + n, m + n + 1
    iRS, iRT = m + n + 2, m + n + 2 + m
    iZS, iZT = iRT + n, iRT + n + m
    rows, lb, ub = [], [], []

    def add(coef, lo, hi):
        rows.append(coef); lb.append(lo); ub.append(hi)

    c = np.zeros(N); c[iS:iS + m] = 1; add(c, 1, 1)
    c = np.zeros(N); c[iT:iT + n] = 1; add(c, 1, 1)
    for i in range(m):           # (A t)_i + rs_i - vA = 0
        c = np.zeros(N); c[iT:iT + n] = A[i]; c[iRS + i] = 1; c[iVA] = -1; add(c, 0, 0)
        c = np.zeros(N); c[iS + i] = 1; c[iZS + i] = 1; add(c, -np.inf, 1)          # s_i <= 1-z
        c = np.zeros(N); c[iRS + i] = 1; c[iZS + i] = -UA; add(c, -np.inf, 0)       # r_i <= U z
    for j in range(n):
        c = np.zeros(N); c[iS:iS + m] = B[:, j]; c[iRT + j] = 1; c[iVB] = -1; add(c, 0, 0)
        c = np.zeros(N); c[iT + j] = 1; c[iZT + j] = 1; add(c, -np.inf, 1)
        c = np.zeros(N); c[iRT + j] = 1; c[iZT + j] = -UB; add(c, -np.inf, 0)
    lo = np.zeros(N); hi = np.full(N, np.inf)
    lo[iVA] = lo[iVB] = -np.inf
    hi[iS:iS + m + n] = 1
    hi[iZS:] = 1
    integ = np.zeros(N); integ[iZS:] = 1
    obj = np.zeros(N)
    if objective is not None:
        obj = objective(dict(m=m, n=n, N=N, iS=iS, iT=iT, iVA=iVA, iVB=iVB))
    res = milp(sense * obj, constraints=LinearConstraint(np.array(rows), lb, ub),
               integrality=integ, bounds=Bounds(lo, hi),
               options=dict(mip_rel_gap=1e-12, time_limit=600))
    if not res.success:
        raise RuntimeError(f"Equilibrium optimization failed: {res.message}")
    x = res.x
    return dict(s=x[iS:iS + m], t=x[iT:iT + n], vA=x[iVA], vB=x[iVB], status=res.status)


# ---------------------------------------------------------------- polar game normal form
def polar_normal_form(p, nu, sizes, S, beta, lam, P=1.0, util=None):
    """Normal form: row = (value action, air action), action 0=check, k=1..K -> sizes[k-1].
    column = catcher call mask (tuple of 0/1 per size). Nuts always calls.
    util: optional function (hI,hII,b,call)->(uI,uII) replacing the chip payoffs."""
    K = len(sizes)
    acts = list(range(K + 1))
    rows = list(itertools.product(acts, acts))
    cols = list(itertools.product([0, 1], repeat=K))

    def pay(hI, hII, a, call):
        if util is not None:
            return util(hI, hII, None if a == 0 else sizes[a - 1], call)
        if a == 0:
            uI = P if (hI == 'V' and hII == 'C') else 0.0
            return uI, -uI
        b = sizes[a - 1]
        allin = abs(b - S) < 1e-12
        if not call:
            return P, -P
        Iwins = (hI == 'V' and hII == 'C')
        if Iwins:
            bon = beta if allin else 0.0
            return P + b + bon, -(P + b) - lam * bon
        return -b, b

    A = np.zeros((len(rows), len(cols))); B = np.zeros_like(A)
    for i, (av, aa) in enumerate(rows):
        for j, mask in enumerate(cols):
            ua = ub = 0.0
            for hI, pI, a in (('V', p, av), ('A', 1 - p, aa)):
                for hII, pII in (('N', nu), ('C', 1 - nu)):
                    call = True if a == 0 else (True if hII == 'N' else bool(mask[a - 1]))
                    if a == 0:
                        call = False
                    x, y = pay(hI, hII, a, call)
                    ua += pI * pII * x; ub += pI * pII * y
            A[i, j] = ua; B[i, j] = ub
    return A, B, rows, cols


# ---------------------------------------------------------------- analytic solution on a grid
def analytic_grid(p, nu, sizes, S, beta, lam, P=1.0):
    """General equilibrium (Prop. 1 + corner Prop. 2): returns dict with gV, gA (gains over check),
    value mix v, air mix a, catcher y."""
    sizes = np.asarray(sizes, float)
    allin = sizes == S
    r = (sizes + lam * beta * allin) / (P + sizes)     # catcher indifference ratio air:value
    rho = (1 - p) / p

    def y_of(g):
        return np.clip(((1 - nu) * P - nu * sizes - g) / ((1 - nu) * (P + sizes)), 0, 1)

    def H(g):
        y = y_of(g)
        return -nu * sizes + (1 - nu) * y * (sizes + beta * allin)

    def amask(g, tol=1e-10):
        h = np.concatenate([[0.0], H(g)])
        M = h.max()
        return h, M, np.where(h >= M - tol)[0]

    rr = np.concatenate([[0.0], r])
    h, M, am = amask(0.0)
    if rr[am].min() <= rho + 1e-12:
        g = 0.0
    else:
        lo, hi = 0.0, (1 - nu) * P
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            _, _, am = amask(mid, tol=0)
            if rr[am].min() <= rho:
                hi = mid
            else:
                lo = mid
        g = hi
    h, M, am = amask(g, tol=1e-7)
    v = np.zeros(len(sizes) + 1)
    if g == 0.0:
        k = am[np.argmin(rr[am])] if rr[am].min() <= rho else am[0]
        # prefer pure on the max-H size; if several, pick the one listed first
        k = am[0] if len(am) == 1 else k
        v[k] = 1
    else:
        lo_i = am[np.argmin(rr[am])]; hi_i = am[np.argmax(rr[am])]
        th = (rho - rr[lo_i]) / (rr[hi_i] - rr[lo_i])
        v[hi_i] = th; v[lo_i] = 1 - th
    a = rr * v            # air mass per action relative to value mass
    a[0] = 0
    air_prob = a * p / (1 - p)   # P(air takes action | air)
    air_prob[0] = 1 - air_prob[1:].sum()
    return dict(gV=M, gA=g, v=v, air=air_prob, y=y_of(g), total_gain=p * M + (1 - p) * g,
                total_EV=p * M + (1 - p) * g + p * (1 - nu) * P)


def G0(b, nu, P=1.0):
    return b * ((1 - 2 * nu) * P - 2 * nu * b) / (P + b)


def bstar(nu, P=1.0):
    """Uncapped chip-game size; zero represents checking."""
    if nu == 0:
        return np.inf
    return max(0.0, P * (1 / np.sqrt(2 * nu) - 1))


def beta_star(nu, S, P=1.0):
    """Break-even bounty with zero bluff gain, including the checking boundary."""
    best = bstar(nu, P)
    if S <= best:
        return 0.0
    if S >= (1 - nu) * P / nu:
        return np.inf
    collect = ((1 - nu) * P - nu * S) / (P + S)
    return (G0(best, nu, P) - G0(S, nu, P)) / collect
