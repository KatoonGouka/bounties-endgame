"""Tasks 1 & 2: characterise ALL Bayes-Nash equilibria of the finite-grid polar bounty game for
lam in {0, .5, 1} with an agent-form MILP (max & min of I's EV, value/air gains, all-in frequencies
over the whole equilibrium set) and compare with the analytic solution common.analytic_grid
(interior Prop. 1 and corner Prop. 2)."""
import numpy as np
from common import analytic_grid, bstar, beta_star
from agentmilp import AgentGame, chip_util

nu, S, P = 0.05, 4.0, 1.0
bs = bstar(nu)
sizes = [0.25, 0.5, 1.0, 1.5, 2.0, round(bs, 6), 2.5, 3.0, 3.5, 3.8, 3.95, S]
K = len(sizes)
print(f"nu={nu} S={S} b*={bs:.4f} beta*={beta_star(nu, S):.4f}  grid={sizes}")
cases = [(p, beta, lam) for p in (0.3, 0.5) for beta in (0.0, 0.3, 0.6, 2.0) for lam in (0.0, 0.5, 1.0)]
cases += [(0.7, 0.3, 0.0), (0.7, 0.6, 0.0), (0.7, 0.6, 1.0), (0.7, 2.0, 0.0), (0.7, 2.0, 1.0),
          (0.5, 3.0, 1.0), (0.5, 6.0, 1.0), (0.8, 2.0, 1.0), (0.9, 2.0, 0.5), (0.9, 0.0, 0.0)]
print(f"{'p':>4} {'beta':>5} {'lam':>4} | {'EV_I min..max':>19} {'analytic':>9} | {'gV min..max':>17} {'an.':>7} | "
      f"{'gA min..max':>15} {'an.':>7} | {'v_allin':>13} {'an.':>6} | {'a_allin':>13} {'an.':>6} | maxreg")
worst = 0
for (p, beta, lam) in cases:
    g = AgentGame(p, nu, K, chip_util(P, S, beta, lam, sizes))
    R = g.ranges()
    an = analytic_grid(p, nu, sizes, S, beta, lam, P)
    base = p * (1 - nu) * P
    anv = dict(EV_I=an['total_EV'], uV=an['gV'] + (1 - nu) * P, uA=an['gA'], v_allin=an['v'][K],
               a_allin=an['air'][K])
    d = max(max(abs(R[k][0] - anv[k]), abs(R[k][1] - anv[k])) for k in anv)
    worst = max(worst, d)
    mr = max(R[k][2] for k in R)
    tag = 'CORNER' if an['gA'] > 1e-12 else ''
    print(f"{p:4.1f} {beta:5.2f} {lam:4.1f} | {R['EV_I'][0]:9.5f}..{R['EV_I'][1]:9.5f} {anv['EV_I']:9.5f} | "
          f"{R['uV'][0]-(1-nu)*P:8.5f}..{R['uV'][1]-(1-nu)*P:8.5f} {an['gV']:7.4f} | "
          f"{R['uA'][0]:7.4f}..{R['uA'][1]:7.4f} {an['gA']:7.4f} | {R['v_allin'][0]:6.4f}..{R['v_allin'][1]:6.4f} "
          f"{anv['v_allin']:6.4f} | {R['a_allin'][0]:6.4f}..{R['a_allin'][1]:6.4f} {anv['a_allin']:6.4f} | {mr:.1e} {tag}")
    if tag:
        used = [(('chk' if i == 0 else sizes[i - 1]), round(an['v'][i], 4), round(an['air'][i], 4))
                for i in range(K + 1) if an['v'][i] > 1e-9 or an['air'][i] > 1e-9]
        print(f"        corner: (action, P(action|value), P(action|air)) = {used}; y at used sizes =",
              [round(an['y'][i - 1], 4) for i in range(1, K + 1) if an['v'][i] > 1e-9])
print(f"{len(cases)} cases. Largest distance from a single analytic profile to a range endpoint: {worst:.6f}")

# At rho=R_S both types always shove. Two distinct call rates support the same
# bettor strategy and change its payoff. Use the zero-gain responses off path.
game = AgentGame(.5, nu, K, chip_util(P, S, 2, .5, sizes))
shove = np.zeros(K + 1)
shove[-1] = 1
for air_gain, expected_EV in [(0, .825), (.1, .815)]:
    calls = np.array([((1 - nu) * P - nu * b) / ((1 - nu) * (P + b)) for b in sizes])
    calls[-1] -= air_gain / ((1 - nu) * (P + S))
    profile = dict(v=shove, a=shove, y=calls)
    assert game.check(profile) < 1e-10
    ev = sum(.5 * (game.c0[h][-1] + game.c1[h][-1] * calls[-1]) for h in 'VA')
    np.testing.assert_allclose(ev, expected_EV)
    print(f"Air-supply equality: catcher calls {calls[-1]:.6f}, bettor EV {ev:.6f}")

# Both endpoint strategies and an interior mixture are equilibria at beta*.
tie_sizes = [1.0, bs, S]
bounty = beta_star(nu, S)
p = .3
game = AgentGame(p, nu, len(tie_sizes), chip_util(P, S, bounty, 1, tie_sizes))
ratio = np.array([(b + (bounty if b == S else 0)) / (P + b) for b in tie_sizes])
calls = np.array([((1 - nu) * P - nu * b) / ((1 - nu) * (P + b)) for b in tie_sizes])
for mass in (0, .5, 1):
    value = np.array([0., 0., 1 - mass, mass])
    air = np.zeros_like(value)
    air[1:] = value[1:] * ratio * p / (1 - p)
    air[0] = 1 - air[1:].sum()
    assert game.check(dict(v=value, a=air, y=calls)) < 1e-10
