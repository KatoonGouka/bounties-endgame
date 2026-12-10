"""Agent-form MILP characterising ALL Bayes-Nash equilibria of the polar one-street game with
arbitrary (non-zero-sum) utilities.  Types: I in {V (prob p), A}, II in {N (prob nu), C}.
NUTS calls (assumed dominant; checked). Strategies: value mix v[0..K], air mix a[0..K] (0 = check),
catcher call prob y[k] at each size. Equilibrium conditions are linear given complementarity
binaries (each I-type payoff is linear in y; the catcher's call-minus-fold gain is linear in (v,a)).
"""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


def chip_util(P, S, beta, lam, sizes):
    def u(hI, hII, k, call):
        if k == 0:
            x = P if (hI == 'V' and hII == 'C') else 0.0
            return x, -x
        b = sizes[k - 1]
        if not call:
            return P, -P
        if hI == 'V' and hII == 'C':
            bon = beta if b == S else 0.0
            return P + b + bon, -(P + b) - lam * bon
        return -b, b
    return u


class AgentGame:
    def __init__(self, p, nu, K, util):
        self.p, self.nu, self.K, self.u = p, nu, K, util
        # nuts dominance check
        for k in range(1, K + 1):
            for hI in 'VA':
                assert util(hI, 'N', k, True)[1] >= util(hI, 'N', k, False)[1] - 1e-12
        # payoff of type hI from action k: c0 + c1*y_k
        self.c0 = {}; self.c1 = {}
        for hI in 'VA':
            c0 = np.zeros(K + 1); c1 = np.zeros(K + 1)
            c0[0] = nu * util(hI, 'N', 0, False)[0] + (1 - nu) * util(hI, 'C', 0, False)[0]
            for k in range(1, K + 1):
                f = util(hI, 'C', k, False)[0]; c = util(hI, 'C', k, True)[0]
                c0[k] = nu * util(hI, 'N', k, True)[0] + (1 - nu) * f
                c1[k] = (1 - nu) * (c - f)
            self.c0[hI], self.c1[hI] = c0, c1
        # catcher gain from calling at k: dV*v_k + dA*a_k
        self.dV = np.array([0] + [p * (util('V', 'C', k, True)[1] - util('V', 'C', k, False)[1]) for k in range(1, K + 1)])
        self.dA = np.array([0] + [(1 - p) * (util('A', 'C', k, True)[1] - util('A', 'C', k, False)[1]) for k in range(1, K + 1)])

    def solve(self, obj_fn, sense=-1):
        K = self.K
        n1 = K + 1
        # layout
        names = {}
        idx = 0
        def blk(name, size):
            nonlocal idx
            names[name] = (idx, idx + size); idx += size
        for nm, sz in (('v', n1), ('a', n1), ('y', K), ('uV', 1), ('uA', 1), ('rV', n1), ('rA', n1),
                       ('zV', n1), ('zA', n1), ('z1', K), ('z2', K)):
            blk(nm, sz)
        N = idx
        I = lambda nm, i=0: names[nm][0] + i
        rows, lo, hi = [], [], []
        def add(d, l, h):
            c = np.zeros(N)
            for k_, v_ in d.items(): c[k_] += v_
            rows.append(c); lo.append(l); hi.append(h)
        allc = np.concatenate([self.c0['V'], self.c0['A'], self.c0['V'] + self.c1['V'], self.c0['A'] + self.c1['A']])
        M = allc.max() - allc.min() + 1.0
        MD = np.abs(np.concatenate([self.dV, self.dA])).max() * 2 + 1.0
        add({I('v', k): 1 for k in range(n1)}, 1, 1)
        add({I('a', k): 1 for k in range(n1)}, 1, 1)
        for hI, uu, rr, zz, ss in (('V', 'uV', 'rV', 'zV', 'v'), ('A', 'uA', 'rA', 'zA', 'a')):
            for k in range(n1):
                d = {I(uu): 1, I(rr, k): -1}
                if k > 0: d[I('y', k - 1)] = -self.c1[hI][k]
                add(d, self.c0[hI][k], self.c0[hI][k])          # u - c1 y - r = c0
                add({I(rr, k): 1, I(zz, k): -M}, -np.inf, 0)
                add({I(ss, k): 1, I(zz, k): 1}, -np.inf, 1)
        for k in range(1, K + 1):
            D = {I('v', k): self.dV[k], I('a', k): self.dA[k]}
            add({I('y', k - 1): 1, I('z1', k - 1): -1}, -np.inf, 0)                 # y <= z1
            add({**D, I('z1', k - 1): -MD}, -MD, np.inf)                              # D >= -MD(1-z1)
            add({I('y', k - 1): -1, I('z2', k - 1): -1}, -np.inf, -1)               # 1-y <= z2
            add({**D, I('z2', k - 1): MD}, -np.inf, MD)                               # D <= MD(1-z2)
        lb = np.zeros(N); ub = np.ones(N)
        for nm in ('uV', 'uA'):
            lb[I(nm)] = -np.inf; ub[I(nm)] = np.inf
        for nm in ('rV', 'rA'):
            ub[names[nm][0]:names[nm][1]] = np.inf
        integ = np.zeros(N)
        for nm in ('zV', 'zA', 'z1', 'z2'):
            integ[names[nm][0]:names[nm][1]] = 1
        obj = obj_fn(names, N, self)
        res = milp(sense * obj, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integ,
                   bounds=Bounds(lb, ub), options=dict(mip_rel_gap=0, time_limit=120))
        if not res.success:
            raise RuntimeError(f"Equilibrium optimization failed: {res.message}")
        x = res.x
        g = lambda nm: x[names[nm][0]:names[nm][1]]
        out = dict(v=g('v'), a=g('a'), y=g('y'), uV=x[I('uV')], uA=x[I('uA')])
        out['EV_I'] = self.p * out['uV'] + (1 - self.p) * out['uA']
        out['regret'] = self.check(out)
        return out

    def check(self, s):
        """Largest bettor type regret or single-size reach-weighted catcher gain."""
        y = np.concatenate([[0], s['y']])
        reg = 0
        for hI, mix in (('V', s['v']), ('A', s['a'])):
            pay = self.c0[hI] + self.c1[hI] * y
            reg = max(reg, pay.max() - mix @ pay)
        for k in range(1, self.K + 1):
            D = self.dV[k] * s['v'][k] + self.dA[k] * s['a'][k]
            best = max(D, 0); got = y[k] * D
            reg = max(reg, best - got)
        return reg

    def ranges(self):
        p = self.p; K = self.K
        def lin(nm, i, coef=1.0):
            def f(names, N, g):
                c = np.zeros(N); c[names[nm][0] + i] = coef; return c
            return f
        def ev(names, N, g):
            c = np.zeros(N); c[names['uV'][0]] = p; c[names['uA'][0]] = 1 - p; return c
        res = {}
        for key, fn in (('EV_I', ev), ('uV', lin('uV', 0)), ('uA', lin('uA', 0)), ('v_allin', lin('v', K)),
                        ('a_allin', lin('a', K))):
            vals = []
            regs = []
            for sense in (1, -1):
                s = self.solve(fn, sense)
                vals.append({'EV_I': s['EV_I'], 'uV': s['uV'], 'uA': s['uA'], 'v_allin': s['v'][K],
                             'a_allin': s['a'][K]}[key])
                regs.append(s['regret'])
            res[key] = (vals[0], vals[1], max(regs))
        return res
