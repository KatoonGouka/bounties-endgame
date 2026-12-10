"""Task 2: closed-form corner solution (continuum of sizes, P=1) vs dense-grid equilibrium algorithm
(common.analytic_grid, itself validated against the all-equilibria MILP in task1_2_nash.py)."""
import numpy as np
from scipy.optimize import brentq
from common import analytic_grid, G0, bstar, beta_star

def corner_closed_form(p, nu, S, beta, lam):
    if not (0 < nu < 0.5 and bstar(nu) < S < (1 - nu) / nu):
        raise ValueError("The construction requires 0 < nu < 1/2 and b* < S < (1-nu)/nu.")
    rho = (1 - p) / p
    R = (S + lam * beta) / (1 + S)
    GS = G0(S, nu) + beta * (1 - nu - nu * S) / (1 + S)
    Hin = lambda g: (np.sqrt(1 - g) - np.sqrt(2 * nu)) ** 2 if 1 - g > 2 * nu else 0.0
    rg = lambda g: 1 - np.sqrt(2 * nu / (1 - g)) if 1 - g > 2 * nu else 0.0
    bg = lambda g: max(0.0, np.sqrt((1 - g) / (2 * nu)) - 1)
    HS = lambda g: GS - g * (S + beta) / (1 + S)
    G0max = (1 - np.sqrt(2 * nu)) ** 2
    # interior?
    if GS <= G0max:        # value prefers b*
        if rg(0) <= rho:
            return dict(kind='interior b*', g=0.0, gV=G0max, b=bstar(nu))
        g = 1 - 2 * nu / (1 - rho) ** 2
        return dict(kind='corner, pure small bet', g=g, gV=Hin(g), b=bg(g))
    if R <= rho:
        return dict(kind='interior all-in', g=0.0, gV=GS, b=S)
    # At the upper endpoint the catcher folds the shove and value loses nu*S.
    g1 = brentq(lambda g: Hin(g) - HS(g), 0, 1 - nu - nu * S)
    if rg(g1) <= rho:
        vS = (rho - rg(g1)) / (R - rg(g1))
        kind = 'corner, mix S & check' if bg(g1) == 0 else 'corner, mix S & b_g'
        return dict(kind=kind, g=g1, gV=Hin(g1), b=bg(g1), vS=vS)
    g = 1 - 2 * nu / (1 - rho) ** 2
    return dict(kind='corner, pure small bet (S unused)', g=g, gV=Hin(g), b=bg(g))

nu, S = 0.05, 4.0
dense = list(np.round(np.linspace(0.005, S - 0.005, 1600), 6)) + [S]
print("p   beta  lam | closed form: kind, gA, gV, b_g, v_S | dense grid: gA, gV, used sizes (v)")
for (p, beta, lam) in [(0.5, 2.0, 1.0), (0.5, 3.0, 1.0), (0.5, 6.0, 1.0), (0.5, 2.0, 0.0), (0.6, 2.0, 0.0),
                       (0.6, 4.0, 0.0), (0.55, 3.0, 0.5), (0.7, 0.6, 0.0), (0.7, 2.0, 1.0), (0.3, 2.0, 1.0)]:
    cf = corner_closed_form(p, nu, S, beta, lam)
    an = analytic_grid(p, nu, dense, S, beta, lam)
    used = [(round(([0] + dense)[i], 3), round(an['v'][i], 4)) for i in range(len(dense) + 1) if an['v'][i] > 1e-9]
    print(f"{p:.2f} {beta:4.1f} {lam:3.1f} | {cf['kind']:<34} gA={cf['g']:.5f} gV={cf['gV']:.5f} b={cf['b']:.3f} "
          f"vS={cf.get('vS', float('nan')):.4f} | gA={an['gA']:.5f} gV={an['gV']:.5f} {used}")

short = corner_closed_form(p=0.5, nu=0.25, S=0.5, beta=10, lam=1)
short_grid = analytic_grid(0.5, 0.25, [0.1, 0.25, 0.49, 0.5], 0.5, 10, 1)
np.testing.assert_allclose([short['b'], short['vS'], short['g'], short['gV']],
                           [0, 1 / 7, 17 / 28, 0], atol=1e-9)
np.testing.assert_allclose([short_grid['v'][0], short_grid['v'][-1], short_grid['y'][-1]],
                           [6 / 7, 1 / 7, 1 / 63], atol=1e-6)
print("Short stack: check/shove mixture", short)
