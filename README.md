# Bounties in the Endgame

[Read the paper](paper.pdf) or [open the editable article](paper.html). The HTML uses native MathML for displayed equations and the four images in `fig/`. All text, equations and figures render offline. To regenerate the PDF, open the HTML in a current Chromium-based browser, print on A4 at 100% scale, use the document margins and turn off browser headers and footers. The document supplies its own page numbers.

## Reproduce the calculations

The [version 1.1 replication archive](https://github.com/KatoonGouka/bounties-endgame/raw/refs/tags/v1.1/bounties_endgame_supplement.zip) contains the article, figures, Python scripts and this guide. Extract the archive and run the commands below from the directory containing this README. Calculations require Python 3, NumPy and SciPy (including `scipy.optimize.milp`). The revision was checked with NumPy 2.4.6 and SciPy 1.17.1. Numerical scripts print their results. LP and mixed-integer solutions use floating-point HiGHS arithmetic. To regenerate the four figures, install Matplotlib and run `python code/figures.py`.

| Paper result | Command | What to compare |
| --- | --- | --- |
| One-street threshold and baseline LPs | `python code/bounty_endgame.py` | Four appendix thresholds, the 400,000-size numerical search and sample equilibrium values |
| Equilibrium multiplicity | `python code/task1_2_nash.py` | Five equilibrium summaries on a 12-size grid for 34 parameter triples, the supply-equality examples and the threshold tie |
| Scarce bluffs | `python code/task2_corner.py` | Continuous construction against a fine size grid, including the short-stack check/shove case |
| Covered bettor | `python code/task3_covered.py` | Call and bluff frequencies, the covered value hand’s gain at a shove, and three grids on which the shove wins, ties or loses |
| Graded hands, Table 1 | `python code/task4c_ranges.py` | Minimum and maximum of both shove frequencies over all optimal bettor strategies, and the largest smaller size |
| Graded hands, bounty sweep | `python code/task4b_fine.py` | One optimal strategy at each quarter-pot bounty, and the minimum/maximum near-all-in mass, including the 0.01-pot bounty |
| Several streets, Section 5 | `python code/task5_nstreet.py` | Seeded zero-sum schedule sweep and both ends of the full-game equilibrium payoff range for each schedule at external bounties of 0, 7/20 and 2 |
| Tournament equity, Table 2 | `python code/task6b_curve.py` | Continuous, quarter-chip and coarse-menu bet sizes and break-even bounties, plus the ICM bluff requirements at the optimal smaller bet and shove |
| ICM finite-menu equilibria | `python code/task6_icm.py` | Independent mixed-integer checks on the coarse menu |
| Exponential utility | `python code/icm_endgame.py` | The CARA optimum compared with numerical maximization |

The two-round proof in Section 5 gives a bettor payoff of 1 chip for bets of 1 and 3, and (180 + 20β)/187 chips for bets of 0.1 and 3.9. The initial pot is 1 chip. The smaller opening bet falls behind at β = 0, ties at β = 7/20, and leads at β = 2. The script independently minimizes and maximizes the bettor’s payoff over the original nine-by-three game for each case.

For Table 1, “shoves / hands” is unconditional on betting. “Shoves / bets” divides that probability by the probability of any bet. Table 2 expresses bet sizes in chips and gains in the units of the chosen utility. The numerical optimization of off-path responses does not establish uniqueness of a full continuum strategy.
