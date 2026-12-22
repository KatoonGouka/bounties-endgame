"""Table 1: range of each frequency over all optimal bettor strategies in the graded-hand games.

The games are zero-sum, so the bettor's optimal strategies are the optimal face of one LP.
Each linear frequency is minimized and maximized on that face. The ratio shoves / bets
is linear-fractional and is optimized by Dinkelbach iteration.
"""
import numpy as np
from scipy.optimize import linprog

SIZES = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 3.75, 4]
K, TOL = len(SIZES), 1e-10


def game(name):
    if name == 'A':                       # 40 equiprobable strengths, strictly higher wins
        q = np.full(40, 1 / 40)
        return np.tril(np.ones((40, 40)), -1), q, q
    win = np.zeros((25, 25))              # air / trap at index 0, then 24 graded levels
    win[1:, 1:] = np.tril(np.ones((24, 24)))
    return win, np.r_[0.6, np.full(24, 0.4 / 24)], np.r_[0.05, np.full(24, 0.95 / 24)]


def ranges(name, beta):
    win, p1, p2 = game(name)
    n1, n2 = win.shape
    nx = n1 * (K + 1)                     # betting probabilities, then one payoff bound per (defender hand, size)
    n = nx + n2 * K
    c = np.zeros(n)
    c[np.arange(n1) * (K + 1)] = -p1 * (win @ p2)
    c[nx:] = -1
    rows = []
    for j in range(n2):
        for k, b in enumerate(SIZES):
            fold, call = np.zeros(n), np.zeros(n)
            at = np.arange(n1) * (K + 1) + k + 1
            fold[at] = -p1 * p2[j]
            call[at] = -p1 * p2[j] * np.where(win[:, j] > 0, 1 + b + (beta if b == 4 else 0), -b)
            fold[nx + j * K + k] = call[nx + j * K + k] = 1
            rows += [fold, call]
    Aeq = np.zeros((n1, n))
    for i in range(n1):
        Aeq[i, i * (K + 1):(i + 1) * (K + 1)] = 1
    A, bounds = np.array(rows), [(0, 1)] * nx + [(None, None)] * (n - nx)

    def lp(obj, extra=None):
        G, h = (A, np.zeros(len(A))) if extra is None else (np.vstack([A, c]), np.r_[np.zeros(len(A)), extra])
        r = linprog(obj, G, h, Aeq, np.ones(n1), bounds, method='highs')
        assert r.status == 0, r.message
        return r

    face = lp(c).fun + TOL

    def mass(ks):
        v = np.zeros(n)
        for k in ks:
            v[np.arange(n1) * (K + 1) + k] = p1
        return v

    def span(v):
        return lp(v, face).fun, -lp(-v, face).fun

    shove, bets = mass([K]), mass(range(1, K + 1))
    ratio = []
    for sign in (1, -1):
        t = 0.3
        for _ in range(20):
            x = lp(sign * (shove - t * bets), face).x
            new = (shove @ x) / (bets @ x)
            if abs(new - t) < 1e-10:
                break
            t = new
        ratio.append(new)
    top = next(k for k in range(K - 1, 0, -1) if span(mass([k]))[1] > 1e-4)
    return span(shove), span(bets), ratio, SIZES[top - 1], span(mass([top]))[0]


if __name__ == '__main__':
    print('model beta | shoves/hands % | bets/hands % | shoves/bets % | largest smaller size (its minimum mass)')
    for name in 'AB':
        for beta in (0, 0.01, 0.25, 0.5, 0.75, 2.25, 6):
            s, b, r, size, low = ranges(name, beta)
            f = lambda v: f"{100 * v[0]:6.2f}..{100 * v[1]:6.2f}"
            print(f"{name} {beta:5.2f} | {f(s)} | {f(b)} | {f(r)} | {size:g} ({low:.4f})", flush=True)
