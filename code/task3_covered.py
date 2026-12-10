"""Task 3: the bettor I is COVERED (II covers I). Only II can collect a bounty: if I is all-in, II calls
and II wins (NUTS vs anything, CATCHER vs AIR), I is eliminated; II gains kappa*beta, I loses mu*beta
in addition to chips.  Claims (P general):
   x_cov(S) = p/(1-p) * S/(P+S+kappa*beta)       (air all-in prob, interior)
   y_cov(S) = ((1-nu)P - nu(S+mu*beta)) / ((1-nu)(P+S+mu*beta))   (catcher call prob)
   value gain at S: G_cov = -nu(S+mu*beta) + (1-nu) y_cov S.
Grid = {S} only (to isolate the all-in node), plus a run with the full grid."""
import numpy as np
from agentmilp import AgentGame

P = 1.0

def cov_util(S, beta, kappa, mu, sizes):
    def u(hI, hII, k, call):
        if k == 0:
            x = P if (hI == 'V' and hII == 'C') else 0.0
            return x, -x
        b = sizes[k - 1]
        allin = abs(b - S) < 1e-12
        if not call:
            return P, -P
        if hI == 'V' and hII == 'C':
            return P + b, -(P + b)
        bust = beta if allin else 0.0
        return -b - mu * bust, b + kappa * bust
    return u

print("nu   S   beta kappa mu | x MILP  x formula  x(beta=0) | y MILP  y formula  y(beta=0) | regret")
for (nu, S, beta, kappa, mu) in [(0.05, 2.0, 1.0, 1.0, 0.0), (0.05, 2.0, 1.0, 1.0, 0.5), (0.05, 2.0, 1.0, 1.0, 1.0),
                                (0.0, 2.0, 1.0, 1.0, 0.0), (0.0, 2.0, 1.0, 1.0, 1.0), (0.1, 1.0, 2.0, 1.0, 0.0),
                                (0.1, 1.0, 2.0, 0.5, 0.0), (0.1, 1.0, 2.0, 1.0, 0.3)]:
    p = 0.3
    g = AgentGame(p, nu, 1, cov_util(S, beta, kappa, mu, [S]))
    R = g.ranges()
    s = g.solve(lambda names, N, gg: np.zeros(N))
    xf = p / (1 - p) * S / (P + S + kappa * beta)
    yf = ((1 - nu) * P - nu * (S + mu * beta)) / ((1 - nu) * (P + S + mu * beta))
    x0 = p / (1 - p) * S / (P + S); y0 = ((1 - nu) * P - nu * S) / ((1 - nu) * (P + S))
    # These one-size games have an active shove and a mixing catcher.
    delta = mu * beta
    baseline_gain = -nu * S + (1 - nu) * S * y0
    jump = -delta * (nu + P * S / ((P + S) * (P + S + delta)))
    observed_gain = s['uV'] - g.c0['V'][0]
    np.testing.assert_allclose([s['a'][1], s['y'][0], observed_gain - baseline_gain],
                               [xf, yf, jump], rtol=0, atol=1e-7)
    print(f"{nu:.2f} {S:3.1f} {beta:4.1f} {kappa:4.1f} {mu:4.1f} | {s['a'][1]:.4f}  {xf:.4f}     {x0:.4f}    | "
          f"{s['y'][0]:.4f}  {yf:.4f}     {y0:.4f}    | {s['regret']:.1e}  (EV_I range {R['EV_I'][0]:.5f}..{R['EV_I'][1]:.5f};"
          f" v_allin {R['v_allin'][0]:.3f}..{R['v_allin'][1]:.3f})")
    print(f"     value gain {observed_gain:.6f}, change at stack cap {jump:.6f}")

# full grid: covered value hand never jumps to all-in; bluff ratio at S shrinks
nu, S = 0.05, 4.0
sizes = [0.5, 1.0, 1.5, 2.0, 2.162278, 3.0, 3.5, S]
for beta, mu in ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0)):
    g = AgentGame(0.3, nu, len(sizes), cov_util(S, beta, 1.0, mu, sizes))
    R = g.ranges()
    print(f"full grid nu={nu} S={S} beta={beta} mu={mu}: EV_I {R['EV_I'][0]:.5f}..{R['EV_I'][1]:.5f}, "
          f"P(value all-in) {R['v_allin'][0]:.3f}..{R['v_allin'][1]:.3f}")

# With no traps and P = S = 1, the smaller bet gains b/(1+b).
# A 0.1-chip elimination loss makes the shove gain 10/21.
for smaller_bet, expected_range in [(0.5, (1, 1)), (10 / 11, (0, 1)), (0.95, (0, 0))]:
    menu = [smaller_bet, 1.0]
    game = AgentGame(0.3, 0.0, len(menu), cov_util(1.0, 0.1, 1.0, 1.0, menu))
    shove_range = game.ranges()['v_allin'][:2]
    np.testing.assert_allclose(shove_range, expected_range, rtol=0, atol=1e-7)
    print(f"Smaller bet {smaller_bet:.6f}, value-shove probability {shove_range}")
