"""Ferguson Basic Endgame (polarized bettor I vs bluff-catcher II) with non-linear
(utility / ICM) payoffs.  One street + multi-street, verification by brute force.

Notation: before the bet I has stack S (behind), II has stack R (behind), pot 2a.
Payoffs are utilities of FINAL stacks: V_I(final stack of I), V_II(final stack of II).
"""
import itertools, math
import numpy as np
from scipy.optimize import minimize_scalar, minimize

# ---------------------------------------------------------------- utilities
def cara(gamma):
    return (lambda x: x) if gamma == 0 else (lambda x: (1 - math.exp(-gamma * (x - 100.0))) / gamma)

def icm(stacks, payouts):
    """Malmuth-Harville ICM equity; busted (zero) players share the bottom places."""
    n = len(stacks); pay = list(payouts) + [0.0] * max(0, n - len(payouts))
    alive = [i for i in range(n) if stacks[i] > 1e-12]; dead = [i for i in range(n) if i not in alive]
    eq = [0.0] * n
    if dead:
        share = sum(pay[len(alive):n]) / len(dead)
        for i in dead: eq[i] = share
    def rec(remaining, place, prob):
        if not remaining: return
        tot = sum(stacks[i] for i in remaining)
        for i in remaining:
            p = prob * stacks[i] / tot
            eq[i] += p * pay[place]
            rec([j for j in remaining if j != i], place + 1, p)
    rec(alive, 0, 1.0)
    return eq

def icm_utils(S, R, a, others, payouts):
    """V_I(x), V_II(y) as functions of final stacks, chips conserved between I and II."""
    T = S + R + 2 * a
    VI = lambda x: icm([x, T - x] + others, payouts)[0]
    VII = lambda y: icm([T - y, y] + others, payouts)[1]
    return VI, VII

# ---------------------------------------------------------------- one street
def one_street_eq(VI, VII, S, R, a, b, P):
    """Closed-form equilibrium (all-strategies-active case)."""
    W = S + 2 * a
    call = (VI(W) - VI(S)) / (VI(W) - VI(S - b))           # II call prob, set by I's utility
    q_over = (VII(R + 2*a + b) - VII(R)) / (VII(R) - VII(R - b))  # q/(1-q) from II's utility
    bluff = P / (1 - P) / q_over                            # loser's bet prob
    win_val = (1 - call) * VI(W) + call * VI(W + b)
    EU_I = P * win_val + (1 - P) * VI(S)
    return dict(call=call, bluff=bluff, EU_I=EU_I)

def bimatrix_4x2(VI, VII, S, R, a, b, P):
    """Normal form: I pure strategies = (winner action, loser action), II = call/fold."""
    W = S + 2*a
    A = np.zeros((4, 2)); B = np.zeros((4, 2))
    for r, (wa, la) in enumerate(itertools.product([0, 1], [0, 1])):   # 1 = bet
        for c, ca in enumerate([1, 0]):                                # col0 call, col1 fold
            ui = uii = 0.0
            for prob, winner, act in [(P, True, wa), (1 - P, False, la)]:
                if not act:      # check -> showdown of pot
                    xi, yi = (W, R) if winner else (S, R + 2*a)
                elif ca:         # bet, call
                    xi, yi = (W + b, R - b) if winner else (S - b, R + 2*a + b)
                else:            # bet, fold
                    xi, yi = W, R
                ui += prob * VI(xi); uii += prob * VII(yi)
            A[r, c] = ui; B[r, c] = uii
    return A, B

def support_enum(A, B, tol=1e-12):
    """Find equilibria with equal-size supports and nonsingular indifference systems."""
    m, n = A.shape; out = []
    for k in range(1, min(m, n) + 1):
        for SI in itertools.combinations(range(m), k):
            for SJ in itertools.combinations(range(n), k):
                # II mix y makes I indifferent on SI; I mix x makes II indifferent on SJ
                My = np.vstack([A[list(SI)][:, list(SJ)] - A[SI[0], list(SJ)], np.ones(k)])[1:]
                My = np.vstack([A[list(SI)][:, list(SJ)][1:] - A[list(SI)][:, list(SJ)][0], np.ones(k)])
                Mx = np.vstack([(B[list(SI)][:, list(SJ)].T)[1:] - (B[list(SI)][:, list(SJ)].T)[0], np.ones(k)])
                rhs = np.zeros(k); rhs[-1] = 1
                try:
                    y = np.linalg.solve(My, rhs); x = np.linalg.solve(Mx, rhs)
                except np.linalg.LinAlgError:
                    continue
                if (y < -tol).any() or (x < -tol).any():
                    continue
                X = np.zeros(m); X[list(SI)] = x; Y = np.zeros(n); Y[list(SJ)] = y
                if (A @ Y).max() <= X @ A @ Y + 1e-10 and (X @ B).max() <= X @ B @ Y + 1e-10:
                    out.append((X, Y))
    return out

# ---------------------------------------------------------------- multi street
def multi_street(VI, VII, S, R, a, bets, P):
    """n-street polarized endgame; I bets or gives up each street, II calls/folds.
    Returns call probs, loser continuation masses m_k, EU_I, plus verification data."""
    n = len(bets); c = np.concatenate([[0.0], np.cumsum(bets)])
    call = [(VI(S + 2*a + c[k-1]) - VI(S - c[k-1])) / (VI(S + 2*a + c[k-1]) - VI(S - c[k]))
            for k in range(1, n + 1)]
    # II indifference, backward: m[k] = mass of losers betting at street k (k=1..n)
    m = [0.0] * (n + 2)
    k = n
    # last street: P V(R-c_n) + (1-P)m_n V(R+2a+c_n) = (P+(1-P)m_n) V(R-c_{n-1})
    m[n] = P * (VII(R - c[n-1]) - VII(R - c[n])) / ((1 - P) * (VII(R + 2*a + c[n]) - VII(R - c[n-1])))
    for k in range(n - 1, 0, -1):
        # (P+(1-P)m_k)F = (P+(1-P)m_{k+1})L + (1-P)(m_k-m_{k+1})Wn
        F, L, Wn = VII(R - c[k-1]), VII(R - c[k]), VII(R + 2*a + c[k])
        m[k] = (P * (L - F) + (1 - P) * m[k+1] * (L - Wn)) / ((1 - P) * (F - Wn))
    # winner value
    reach, wv = 1.0, 0.0
    for k in range(1, n + 1):
        wv += reach * (1 - call[k-1]) * VI(S + 2*a + c[k-1]); reach *= call[k-1]
    wv += reach * VI(S + 2*a + c[n])
    EU_I = P * wv + (1 - P) * VI(S)
    return dict(call=call, m=m[1:n+1], EU_I=EU_I, win_val=wv)

def verify_multi(VI, VII, S, R, a, bets, P):
    """Brute-force check: no pure (stopping-rule) deviation improves either player."""
    sol = multi_street(VI, VII, S, R, a, bets, P)
    n = len(bets); c = np.concatenate([[0.0], np.cumsum(bets)])
    call, m = sol['call'], sol['m']
    def payoff(I_win_stop, I_lose_stop, II_call_upto, mixed_I=None, mixed_II=None):
        pass
    # I's types: a pure strategy = number of streets t he bets (stops before street t+1).
    # II pure strategy = number of streets u she calls (folds at street u+1).
    def outcome(t, u, winner):
        # I bets streets 1..t, II calls 1..u
        if t <= u:   # I stops betting first (or both through n): showdown with c_t
            return (S + 2*a + c[t], R - c[t]) if winner else (S - c[t], R + 2*a + c[t])
        return (S + 2*a + c[u], R - c[u])          # II folds at street u+1 <= t
    # mixed II: prob calls exactly u streets
    pu = []; reach = 1.0
    for u in range(n):
        pu.append(reach * (1 - call[u])); reach *= call[u]
    pu.append(reach)
    # mixed I loser: prob bets exactly t streets
    mm = [1.0] + list(m) + [0.0]
    pt = [mm[t] - mm[t+1] for t in range(n + 1)]
    EI_win = [sum(pu[u] * VI(outcome(t, u, True)[0]) for u in range(n+1)) for t in range(n+1)]
    EI_lose = [sum(pu[u] * VI(outcome(t, u, False)[0]) for u in range(n+1)) for t in range(n+1)]
    EII = [sum(P * VII(outcome(n, u, True)[1]) + (1-P) * sum(pt[t] * VII(outcome(t, u, False)[1]) for t in range(n+1))
               for _ in [0]) for u in range(n+1)]
    return sol, pt, EI_win, EI_lose, EII

# ================================================================= experiments
if __name__ == '__main__':
    np.set_printoptions(precision=5, suppress=True)
    print("=== 1. One street, CARA closed form  b* = ln(1+sqrt(1-exp(-gamma*pot)))/gamma ===")
    a = 0.5   # pot = 1
    for gamma in [0.05, 0.2, 0.5, 1.0, 2.0, 5.0]:
        V = cara(gamma); S = R = 100.0
        f = lambda b: -one_street_eq(V, cara(0), S, R, a, b, 0.3)['EU_I']
        res = minimize_scalar(f, bounds=(1e-6, min(99., 10/gamma)), method='bounded', options={'xatol': 1e-10})
        closed = math.log(1 + math.sqrt(1 - math.exp(-gamma * 2 * a))) / gamma
        print(f"gamma={gamma:5.2f}  numeric b*={res.x:.6f}  closed={closed:.6f}  (pot fraction {closed/(2*a):.3f})")

    print("\n=== 2. One street: closed form vs support enumeration of 4x2 bimatrix (3-handed ICM) ===")
    pay = [50, 30, 20]
    for (S0, R0, O, b, P) in [(30, 30, [30], 10, 0.3), (50, 20, [20], 12, 0.25), (20, 50, [20], 15, 0.2)]:
        a = 3.0; S, R = S0 - a, R0 - a
        VI, VII = icm_utils(S, R, a, O, pay)
        cf = one_street_eq(VI, VII, S, R, a, b, P)
        A, B = bimatrix_4x2(VI, VII, S, R, a, b, P)
        eqs = support_enum(A, B)
        print(f"stacks I={S0} II={R0} III={O} pot={2*a} b={b} P={P}")
        print(f"  closed form: II call={cf['call']:.5f}  I bluff={cf['bluff']:.5f}  EU_I={cf['EU_I']:.5f}"
              f"   [chip-EV: call={2*a/(2*a+b):.5f} bluff={P/(1-P)*b/(2*a+b):.5f}]")
        for X, Y in eqs:
            # rows: (wc,lc),(wc,lb),(wb,lc),(wb,lb)
            print(f"  NE found: I={X}  II(call,fold)={Y}  -> loser bluff prob={X[1]+X[3]:.5f}")

    print("\n=== 3. One street ICM: optimal bet size (I's equity only) ===")
    for (S0, R0, O) in [(30, 30, [30]), (45, 45, [10]), (60, 20, [20]), (20, 60, [20]), (40, 40, [5, 5, 10])]:
        a = 2.0; S, R = S0 - a, R0 - a
        payo = [50, 30, 20] if len(O) == 1 else [50, 30, 20, 0, 0][:2 + len(O)]
        VI, VII = icm_utils(S, R, a, O, payo)
        bmax = min(S, R)
        bs = np.linspace(1e-3, bmax, 20001)
        ev = np.array([one_street_eq(VI, VII, S, R, a, b, 0.3)['EU_I'] for b in bs])
        i = ev.argmax(); bl = one_street_eq(VI, VII, S, R, a, bs[i], 0.3)['bluff']
        print(f"I={S0} II={R0} others={O} pot={2*a}: b*={bs[i]:.2f} ({bs[i]/(2*a):.2f} pot), max={bmax}, "
              f"EU_I(b*)={ev[i]:.4f} EU_I(allin)={ev[-1]:.4f} EU_I(b=pot)={one_street_eq(VI,VII,S,R,a,2*a,0.3)['EU_I']:.4f}"
              f"  check-only EU={0.3*VI(S+2*a)+0.7*VI(S):.4f}  bluff(b*)={bl:.3f}")

    print("\n=== 4. Independence of b* from II's utility (II chip-EV vs II very risk averse) ===")
    a = 0.5; VI = cara(0.5)
    for VII in [cara(0.0), cara(0.5), cara(3.0)]:
        f = lambda b: -one_street_eq(VI, VII, 100, 100, a, b, 0.2)['EU_I']
        r = minimize_scalar(f, bounds=(1e-6, 50), method='bounded')
        print(f"  b*={r.x:.5f}  bluff at b*={one_street_eq(VI, VII, 100, 100, a, r.x, 0.2)['bluff']:.4f}")

    print("\n=== 5. Multi-street: brute-force Nash verification (2 and 3 streets, ICM) ===")
    a = 2.0; S, R = 28.0, 28.0; VI, VII = icm_utils(S, R, a, [30], [50, 30, 20])
    for bets in [[4, 12], [3, 6, 15]]:
        sol, pt, EW, EL, EII = verify_multi(VI, VII, S, R, a, bets, 0.25)
        print(f" bets={bets} call={np.round(sol['call'],5)} loser-stop-dist={np.round(pt,5)}")
        print(f"   I-winner payoff by #bets={np.round(EW,6)}   I-loser={np.round(EL,6)}   II by #calls={np.round(EII,6)}")

    print("\n=== 6. Does geometric sizing survive? total stake fixed, optimise split ===")
    def best_split(VI, VII, S, R, a, total, n, P=0.2):
        # parametrise by cumulative fractions
        def neg(z):
            w = np.exp(z) / np.exp(z).sum()
            return -multi_street(VI, VII, S, R, a, list(total * w), P)['EU_I']
        best = None
        for z0 in itertools.product([-1, 0, 1], repeat=n):
            r = minimize(neg, np.array(z0, float), method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 20000})
            if best is None or r.fun < best.fun: best = r
        w = np.exp(best.x) / np.exp(best.x).sum(); return total * w, -best.fun
    def geo(a, total, n):
        r = ((1 + total / a) ** (1 / n) - 1) / 2  # bet/pot ratio: pot grows by (1+2r)
        pot = 2 * a; out = []
        for _ in range(n): out.append(r * pot); pot *= (1 + 2 * r)
        return out
    for name, (VI, VII, S, R, a, total) in {
        'chipEV': (cara(0), cara(0), 100., 100., 0.5, 13.0),
        'CARA gamma=0.3': (cara(0.3), cara(0.3), 100., 100., 0.5, 13.0),
        'CARA gamma=1': (cara(1.0), cara(1.0), 100., 100., 0.5, 13.0),
        'ICM 30/30/30 pot4 allin': (*icm_utils(28., 28., 2., [30], [50, 30, 20]), 28., 28., 2., 28.0),
        'ICM 30/30/30 pot4 total14': (*icm_utils(28., 28., 2., [30], [50, 30, 20]), 28., 28., 2., 14.0),
    }.items():
        g = geo(a, total, 2); bs, v = best_split(VI, VII, S, R, a, total, 2)
        vg = multi_street(VI, VII, S, R, a, g, 0.2)['EU_I']
        pot2 = 2*a + 2*bs[0]
        print(f" {name:26s} geometric={np.round(g,3)} EU={vg:.6f} | optimal split={np.round(bs,3)} EU={v:.6f}"
              f"  ratios b1/pot1={bs[0]/(2*a):.3f} b2/pot2={bs[1]/pot2:.3f}")

    print("\n=== 7. Multi-street, sizes free (no total constraint) ===")
    for name, (VI, VII, S, R, a) in {
        'CARA gamma=1 pot=1': (cara(1.0), cara(1.0), 100., 100., 0.5),
        'ICM 30/30/30 pot4': (*icm_utils(28., 28., 2., [30], [50, 30, 20]), 28., 28., 2.),
    }.items():
        for n in [1, 2, 3]:
            def neg(z):
                bets = list(np.exp(z))
                if sum(bets) > min(S, R): return 1e9
                return -multi_street(VI, VII, S, R, a, bets, 0.2)['EU_I']
            best = None
            for z0 in itertools.product([-1, 0.5, 2], repeat=n):
                r = minimize(neg, np.array(z0, float), method='Nelder-Mead', options={'xatol': 1e-10, 'fatol': 1e-14, 'maxiter': 20000})
                if best is None or r.fun < best.fun: best = r
            bets = np.exp(best.x); pots = 2*a + 2*np.concatenate([[0], np.cumsum(bets)[:-1]])
            print(f" {name} n={n}: bets={np.round(bets,4)} bet/pot={np.round(bets/pots,4)} EU_I={-best.fun:.6f}")
