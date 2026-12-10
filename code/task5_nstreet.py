"""Task 5: n-street bounty neutrality (Ferguson polar model, nu=0).
I: VALUE (p) beats II's catcher; AIR loses. Only I bets; a check ends the hand (showdown).
Stake schedule r_1..r_n (bet = r_k * pot), prod(1+2r_k) = T = (P+2S)/P (last bet all-in).
Bounty beta to I if all n bets are called and I has VALUE (II busted); zero-sum (lam=1) LP.
Claim: V = p * (P*T + beta) * prod 1/(1+r_k)  (when air supply suffices), maximised at equal r_k."""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from common import nash_milp

rng = np.random.default_rng(1)


def game_value(p, P, r, beta):
    n = len(r)
    pots = [P]
    for k in range(n):
        pots.append(pots[-1] * (1 + 2 * r[k]))
    bets = [r[k] * pots[k] for k in range(n)]
    cum = np.concatenate([[0], np.cumsum(bets)])          # cum[k] = sum of first k bets
    # variables: sigma_V(1..n), sigma_A(1..n), t ; sigma(0)=1
    nv = 2 * n + 1

    def payoff_row(j):
        """coefficients (on sigma vars) and constant, for II vertex j (calls first j bets)."""
        coef = np.zeros(nv); const = 0.0
        for h, ph, off in (('V', p, 0), ('A', 1 - p, n)):
            def sig(k):  # returns (index or None, const)
                return (None, 1.0) if k == 0 else (off + k - 1, 0.0)
            # check at street k (k=1..n) reached if k-1 <= j : prob sigma(k-1)-sigma(k)
            for k in range(1, n + 1):
                if k - 1 > j:
                    break
                val = (P + cum[k - 1]) if h == 'V' else -cum[k - 1]
                i0, c0 = sig(k - 1); i1, _ = sig(k)
                if i0 is None: const += ph * val
                else: coef[i0] += ph * val
                coef[i1] -= ph * val
            # bet at street j+1 and fold (j<n)
            if j < n:
                i1, _ = sig(j + 1)
                coef[i1] += ph * (P + cum[j])
            else:
                i1, _ = sig(n)
                coef[i1] += ph * ((P + cum[n] + beta) if h == 'V' else -cum[n])
        return coef, const

    A_ub, b_ub = [], []
    for j in range(n + 1):
        coef, const = payoff_row(j)
        row = -coef.copy(); row[-1] = 1.0           # t - coef.sigma <= const
        A_ub.append(row); b_ub.append(const)
    for off in (0, n):                               # sigma(k) <= sigma(k-1)
        for k in range(1, n):
            row = np.zeros(nv); row[off + k] = 1; row[off + k - 1] = -1
            A_ub.append(row); b_ub.append(0)
    c = np.zeros(nv); c[-1] = -1
    bounds = [(0, 1)] * (2 * n) + [(None, None)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    return -res.fun


def formula(p, P, r, beta):
    T = np.prod(1 + 2 * np.asarray(r))
    return p * (P * T + beta) * np.prod(1 / (1 + np.asarray(r)))


def air_needed(r, beta, lam=1.0, P=1.0):
    """air mass (relative to value) that must bet on street 1 so that II is indifferent everywhere."""
    n = len(r)
    pots = [P]
    for k in range(n):
        pots.append(pots[-1] * (1 + 2 * r[k]))
    bn = r[-1] * pots[n - 1]
    A = (bn + lam * beta) / (pots[n - 1] + bn)
    for k in range(n - 2, -1, -1):
        A = (A * (1 + 2 * r[k]) + r[k]) / (1 + r[k])
    return A


P, S = 1.0, 6.0
T = (P + 2 * S) / P
for n in (2, 3):
    req = (T ** (1 / n) - 1) / 2
    print(f"\n n={n}: T={T}, geometric r={req:.4f}")
    for p in (0.3,):
        for beta in (0.0, 1.0, 3.0):
            rho = (1 - p) / p
            eq = [req] * n
            Veq_lp, Veq_f = game_value(p, P, eq, beta), formula(p, P, eq, beta)
            print(f"  p={p} beta={beta}: equal schedule LP={Veq_lp:.6f} formula={Veq_f:.6f} "
                  f"air needed={air_needed(eq, beta):.4f} (supply rho={rho:.4f})")
            worst_gap, n_viol, max_formula_err = -np.inf, 0, 0
            for trial in range(300):
                wts = rng.dirichlet(np.ones(n) * 0.7)
                u = wts * np.log(T)
                r = (np.exp(u) - 1) / 2
                lp = game_value(p, P, r, beta)
                f = formula(p, P, r, beta)
                if air_needed(r, beta) <= rho:
                    max_formula_err = max(max_formula_err, abs(lp - f))
                worst_gap = max(worst_gap, lp - Veq_lp)
                if lp > Veq_lp + 1e-9: n_viol += 1
                # pure product check (independent of LP)
                assert np.prod(1 / (1 + r)) <= np.prod(1 / (1 + np.array(eq))) + 1e-12
            print(f"     300 random schedules: max(LP - LP_equal) = {worst_gap:.2e}, violations={n_viol}, "
                  f"max |LP - formula| (non-corner) = {max_formula_err:.2e}")

# In the zero-sum corner, always folding caps the payoff at the initial pot.
print("\n corner check (n=2, p=0.6, rho=0.667):")
for beta in (0.0, 2.0, 6.0, 12.0):
    eq = [((T ** 0.5) - 1) / 2] * 2
    print(f"  beta={beta}: LP={game_value(0.6, P, eq, beta):.5f} formula={formula(0.6, P, eq, beta):.5f} "
          f"air needed={air_needed(eq, beta):.3f}")


def two_round_payoff_range(bets, p, pot, bounty, loss_fraction):
    """Optimize the bettor's equilibrium payoff in the two-round strategic form."""
    plans = list(product(range(3), repeat=2))  # number of bets for value and air
    bettor = np.zeros((len(plans), 3))
    defender = np.zeros_like(bettor)
    for i, plan in enumerate(plans):
        for calls in range(3):
            for hand, probability in enumerate((p, 1 - p)):
                rounds = plan[hand]
                matched = sum(bets[:min(calls, rounds)])
                wins = rounds > calls or hand == 0
                chips = pot + matched if wins else -matched
                bonus = bounty if hand == 0 and rounds == calls == 2 else 0
                bettor[i, calls] += probability * (chips + bonus)
                defender[i, calls] += probability * (pot - chips - loss_fraction * bonus)

    def payoff_objective(layout):
        c = np.zeros(layout['N'])
        c[layout['iVA']] = 1
        return c

    return [nash_milp(bettor, defender, payoff_objective, sense)['vA'] for sense in (1, -1)]


# Compare both endpoints in the full game to the analytic values on each
# side of the crossing, and at the crossing itself (Section 5).
for bounty in (0, 7 / 20, 2):
    for bets, expected in [([1, 3], 1.0), ([0.1, 3.9], (180 + 20 * bounty) / 187)]:
        result = two_round_payoff_range(bets, p=.5, pot=1, bounty=bounty, loss_fraction=0)
        np.testing.assert_allclose(result, [expected, expected], rtol=0, atol=1e-8)
        print(f"External reward {bounty:g}, bets {bets}, equilibrium payoff range {result}")
