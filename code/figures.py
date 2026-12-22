"""Task 7: figures (300 dpi, serif, greyscale)."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import G0, bstar, beta_star

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
                     'mathtext.fontset': 'dejavuserif', 'font.size': 10, 'axes.linewidth': 0.8,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'legend.frameon': False})
OUT = 'fig/'
styles = [dict(color='black', ls='-'), dict(color='0.35', ls='--'), dict(color='0.55', ls='-.'), dict(color='0.15', ls=':')]

# (a) value gain vs bet size, nu=0.05, S=4
nu, S = 0.05, 4.0
bst, Bst = bstar(nu), beta_star(nu, S)
b = np.linspace(0.001, S, 600)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(b, G0(b, nu), color='black', lw=1.2, label=r'$G_0(b)$, $b<S$')
for k, (beta, mk) in enumerate([(0.0, 'o'), (Bst, 's'), (2 * Bst, 'D')]):
    GS = G0(S, nu) + beta * (1 - nu - nu * S) / (1 + S)
    ax.plot([S], [GS], marker=mk, color='black', mfc='white' if k == 0 else ('0.5' if k == 1 else 'black'),
            ls='none', ms=6, label=[r'$G(S)$, $\beta=0$', r'$G(S)$, $\beta=\beta^*$', r'$G(S)$, $\beta=2\beta^*$'][k])
ax.axhline(G0(bst, nu), color='0.6', lw=0.6, ls=':')
ax.axvline(bst, color='0.6', lw=0.6, ls=':')
ax.annotate(r'$b^*=1/\sqrt{2\nu}-1$', xy=(bst, 0.02), xytext=(bst - 1.9, 0.08), fontsize=8,
            arrowprops=dict(arrowstyle='-', color='0.5', lw=0.5))
ax.set_xlabel(r'bet size $b$ (pot $=1$)')
ax.set_ylabel(r'value-hand gain over checking')
ax.set_xlim(0, S + 0.25); ax.set_ylim(0, 0.75)
ax.set_title(rf'$\nu={nu}$, $S={S:g}$, $\beta^*={Bst:.3f}$', fontsize=9)
ax.legend(fontsize=7.5, loc='upper left')
fig.tight_layout(); fig.savefig(OUT + 'fig_a_value_gain.png', dpi=300); plt.close(fig)

# (b) beta* vs S
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for k, nu_ in enumerate([0.02, 0.05, 0.10]):
    dz = (1 - nu_) / nu_
    Ss = np.linspace(0.01, min(dz * 0.999, 30), 800)
    bs_ = np.array([beta_star(nu_, s) for s in Ss])
    ax.plot(Ss, bs_, label=rf'$\nu={nu_}$ ($b^*={bstar(nu_):.2f}$, dead zone $S\geq{dz:.0f}$)', lw=1.1, **styles[k])
ax.set_xlabel(r'effective stack $S$ (pot $=1$)')
ax.set_ylabel(r'bounty threshold $\beta^*$ (pot units)')
ax.set_xlim(0, 16); ax.set_ylim(0, 6)
ax.legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(OUT + 'fig_b_beta_star.png', dpi=300); plt.close(fig)

# (c) CARA b* vs pot
fig, ax = plt.subplots(figsize=(4.6, 3.2))
pots = np.linspace(0.01, 200, 800)
for k, gamma in enumerate([0.01, 0.02, 0.05, 0.1]):
    s = np.sqrt(1 - np.exp(-gamma * pots))
    ax.plot(pots, np.log(1 + s) / gamma, lw=1.1, label=rf'$\gamma={gamma}$', **styles[k])
    ax.axhline(np.log(2) / gamma, color='0.7', lw=0.6, ls=':')
ax.set_xlabel('pot (chips)')
ax.set_ylabel(r'optimal bet $b^*=\ln(1+s)/\gamma$ (chips)')
ax.set_ylim(0, 75)
ax.text(95, 72, r'caps $\ln 2/\gamma$ (dotted)', fontsize=7.5, color='0.3')
ax.legend(fontsize=7.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2)
fig.tight_layout(); fig.savefig(OUT + 'fig_c_cara.png', dpi=300); plt.close(fig)

# (d) bluff ratio vs size, covered bluffer vs covering bluffer
P, S = 1.0, 4.0
bb = np.linspace(0.001, S, 400)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.plot(bb, bb / (P + bb), color='black', lw=1.1, label=r'chip game: $b/(P+b)$')
for k, (beta, mk) in enumerate([(1.0, 's'), (3.0, 'D')]):
    ax.plot([S], [S / (P + S + beta)], marker=mk, color='black', mfc='white', ls='none', ms=6,
            label=rf'covered bettor, $\kappa\beta={beta:g}$: $S/(P+S+\kappa\beta)$')
    ax.plot([S], [(S + beta) / (P + S)], marker=mk, color='0.45', ls='none', ms=6,
            label=rf'covering bettor, $\lambda\beta={beta:g}$: $(S+\lambda\beta)/(P+S)$')
ax.set_xlabel(r'bet size $b$ ($S=4$ is all-in)')
ax.set_ylabel(r'bluffs per value bet (air : value)')
ax.set_xlim(0, S + 0.3); ax.set_ylim(0, 1.7)
ax.legend(fontsize=6.8, loc='upper left')
fig.tight_layout(); fig.savefig(OUT + 'fig_d_bluff_ratio.png', dpi=300); plt.close(fig)
print('figures written')
