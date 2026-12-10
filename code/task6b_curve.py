"""Continuous and discrete best smaller bets for Table 2, using the same payoff model."""
import numpy as np
from scipy.optimize import minimize_scalar

from agentmilp import AgentGame
from task6_icm import S, make_util, sizes


def gain(bet, chip):
    game = AgentGame(.3, .05, 1, make_util(0, chip, bet_sizes=[bet]))
    call = (game.c0['A'][0] - game.c0['A'][1]) / game.c1['A'][1]
    value_gain = game.c0['V'][1] + game.c1['V'][1] * call - game.c0['V'][0]
    return value_gain, (1 - game.nu) * call


for chip in (True, False):
    result = minimize_scalar(lambda bet: -gain(bet, chip)[0], bounds=(0, S), method='bounded')
    if not result.success:
        raise RuntimeError(result.message)
    all_in, collect = gain(S, chip)
    if not chip:
        for bet in (result.x, S):
            utility = make_util(0, False, bet_sizes=[bet])
            fold = utility('V', 'C', 1, False)[1]
            lose = utility('V', 'C', 1, True)[1]
            win = utility('A', 'C', 1, True)[1]
            required = (fold - lose) / (win - fold)
            assert 0 < required < 7 / 3
            print(f"ICM bet {bet:.6f}: catcher fold={fold:.6f}, lose={lose:.6f}, "
                  f"win={win:.6f}, required bluffs per value={required:.6f}, supply=7/3")
    for label, best in [('continuous', result.x),
                        ('quarter-chip grid', max(np.arange(.25, S, .25), key=lambda b: gain(b, chip)[0])),
                        ('MILP menu', max(sizes[:-1], key=lambda b: gain(b, chip)[0]))]:
        best_gain = gain(best, chip)[0]
        crossing = (best_gain - all_in) / collect
        print(f"{'chips' if chip else 'ICM dollars'}, {label}: size={best:.6f}, gain={best_gain:.6f}, "
              f"all-in={all_in:.6f}, slope={collect:.6f}, threshold={crossing:.6f}")
        if label == 'continuous':
            np.testing.assert_allclose(crossing, 4.601525 if chip else 2.136802, atol=1e-6)
