"""Task 6: ICM + bounty, 3 players. I (45 behind) vs II (20 behind) in a pot of 4; C (31) has folded.
Payouts $50/$30/$20 (Malmuth-Harville ICM), bounty on II's head $B paid to I if II busts.
Utilities in $: U_I = ICM_I + B*[II busts], U_II = ICM_II (busted II gets 3rd prize).
Same polar one-street game (p=0.3 value, nu=0.05 nuts). All equilibria via agent-form MILP."""
import itertools
import numpy as np
from agentmilp import AgentGame

prizes = [50.0, 30.0, 20.0]

def icm(stacks):
    st = np.array(stacks, float); n = len(st)
    eq = np.zeros(n)
    alive = [i for i in range(n) if st[i] > 1e-9]
    dead = [i for i in range(n) if st[i] <= 1e-9]
    # busted players take the last places (only one can bust here)
    for k, i in enumerate(dead):
        eq[i] = prizes[n - 1 - k]
    m = len(alive); pz = prizes[:m]
    for order in itertools.permutations(alive):
        pr = 1.0; rem = st[list(alive)].sum()
        for i in order:
            pr *= st[i] / rem; rem -= st[i]
        for place, i in enumerate(order):
            eq[i] += pr * pz[place]
    return eq

I0, II0, C0, P = 45.0, 20.0, 31.0, 4.0
S = II0
sizes = [2, 4, 6, 8, 8.65, 10, 12, 14, 16, 18, 19, 20]
K = len(sizes)

def make_util(B, chip=False, bet_sizes=None):
    menu = sizes if bet_sizes is None else bet_sizes
    def u(hI, hII, k, call):
        Iwins = (hI == 'V' and hII == 'C')
        if k == 0:
            st = (I0 + P, II0) if Iwins else (I0, II0 + P)
        else:
            b = menu[k - 1]
            if not call:
                st = (I0 + P, II0)
            elif Iwins:
                st = (I0 + P + b, II0 - b)
            else:
                st = (I0 - b, II0 + P + b)
        if chip:
            bust = st[1] <= 1e-9
            return st[0] + (B if bust else 0), st[1]
        e = icm([st[0], st[1], C0])
        bust = st[1] <= 1e-9
        return e[0] + (B if bust else 0.0), e[1]
    return u

if __name__ == '__main__':
    print("baseline ICM (before hand, pot split 2/2):", np.round(icm([I0 + 2, II0 + 2, C0]), 3))
    print("ICM if I wins pot:", np.round(icm([I0 + P, II0, C0]), 3), " if II busted by all-in:", np.round(icm([I0 + P + S, 0, C0]), 3))
    p, nu = 0.3, 0.05
    for chip in (True, False):
        for B in (0.0, 2.0, 5.0, 10.0, 20.0):
            g = AgentGame(p, nu, K, make_util(B, chip))
            s = g.solve(lambda names, N, gg: np.zeros(N))
            R = g.ranges()
            used = [(('chk' if i == 0 else sizes[i - 1]), round(s['v'][i], 3)) for i in range(K + 1) if s['v'][i] > 1e-6]
            bl = [(sizes[i - 1], round(s['a'][i], 3)) for i in range(1, K + 1) if s['a'][i] > 1e-6]
            print(f"{'CHIP-EV' if chip else 'ICM $'} B={B:5.1f}: value plays {used}, air bluffs {bl}; "
                  f"EV_I range {R['EV_I'][0]:.4f}..{R['EV_I'][1]:.4f}; P(value all-in) {R['v_allin'][0]:.3f}..{R['v_allin'][1]:.3f};"
                  f" value gain over check {s['uV'] - g.c0['V'][0]:.4f}; regret {s['regret']:.1e}")
            # value-hand payoff of each size under the equilibrium y (indifference-based) for reporting
            if (not chip) and B in (0.0, 10.0):
                y = np.concatenate([[0], s['y']])
                pay = g.c0['V'] + g.c1['V'] * y
                print("     value payoff by action (check, sizes...):", np.round(pay - pay[0], 4))
    # threshold bounty in $ for the jump (ICM)
    lo, hi = 0.0, 40.0
    for _ in range(30):
        mid = (lo + hi) / 2
        g = AgentGame(p, nu, K, make_util(mid, False))
        s = g.solve(lambda names, N, gg: np.zeros(N))
        if s['v'][K] > 0.5: hi = mid
        else: lo = mid
    print(f"ICM: all-in threshold bounty B* ~ {hi:.3f} $")
    lo, hi = 0.0, 40.0
    for _ in range(30):
        mid = (lo + hi) / 2
        g = AgentGame(p, nu, K, make_util(mid, True))
        s = g.solve(lambda names, N, gg: np.zeros(N))
        if s['v'][K] > 0.5: hi = mid
        else: lo = mid
    print(f"chip-EV: all-in threshold bounty B* ~ {hi:.3f} chips (formula with grid best size 8.65: see report)")
