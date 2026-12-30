"""Figure 8 (res_C_commit.png): when direction becomes available during a stroke (Section 5.6).

(a) Cumulative share of settled strokes over the analyzed segment, from streaming_commit.csv
(bearing_timing_identity.py); (b) eight-way accuracy by prefix, mean of per-participant fold means
with a seeded bootstrap band, from early_prediction.csv (prefix_accuracy.py).
Writes outputs/figures/res_C_commit.png: python3 fig8_commitment.py
"""
import _setup  # noqa: F401
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import paths

D = paths.out_dir('results', 'bearing_timing_identity') + os.sep
DP = paths.out_dir('results', 'prefix_accuracy') + os.sep
OUT = paths.out_dir('figures') + os.sep
ACCENT = '#1E6696'; DIAG = '#B06628'; MUTE = '#8C8C8C'; INK = '#333333'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bbbbbb',
                     'axes.linewidth': .7, 'figure.dpi': 200, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK})
np.random.seed(0)

sc = pd.read_csv(D + 'streaming_commit.csv').dropna(subset=['commit_frac'])
ep = pd.read_csv(DP + 'early_prediction.csv')
per = ep.groupby(['frac', 'subject']).acc.mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax = axes[0]
gr = np.linspace(.2, 1., 200)
cum = [100 * (sc.commit_frac <= t).mean() for t in gr]
ax.plot(gr * 100, cum, color=ACCENT, lw=2)
ax.fill_between(gr * 100, 0, cum, color=ACCENT, alpha=.10)
ax.axhline(50, color=MUTE, lw=.9, ls=':')
ax.plot(50, 100 * (sc.commit_frac <= .5).mean(), 'o', color=DIAG, ms=6)
ax.annotate('median settles at 50%\nof the segment,\n182 ms before lift',
            (50, 54), textcoords='offset points', xytext=(8, -34), fontsize=7.4, color=DIAG)
ax.set_xlabel('progress through the analysed segment (%)')
ax.set_ylabel('correctly classified strokes\nthat have settled (%)')
ax.set_xlim(20, 100); ax.set_ylim(0, 100)
ax.set_title('(a) When the value is available', fontsize=9)
ax.spines[['top', 'right']].set_visible(False)
ax = axes[1]
fr = sorted(per.frac.unique())
mu = [per[per.frac == f].acc.mean() * 100 for f in fr]
lo = [np.percentile([per[per.frac == f].acc.sample(frac=1, replace=True).mean() * 100
                     for _ in range(400)], 2.5) for f in fr]
hi = [np.percentile([per[per.frac == f].acc.sample(frac=1, replace=True).mean() * 100
                     for _ in range(400)], 97.5) for f in fr]
ax.fill_between(np.array(fr) * 100, lo, hi, color=ACCENT, alpha=.18, lw=0)
ax.plot(np.array(fr) * 100, mu, '-o', color=ACCENT, lw=2, ms=6)
ax.axhline(mu[-1], color=MUTE, lw=.9, ls='--')
ax.annotate(f'{mu[-2]:.1f}%', (fr[-2] * 100, mu[-2]), textcoords='offset points',
            xytext=(-14, -16), fontsize=8, color=ACCENT)
ax.annotate(f'{mu[-1]:.1f}%', (fr[-1] * 100, mu[-1]), textcoords='offset points',
            xytext=(-30, 7), fontsize=8, color=ACCENT)
ax.text(52, 38.5, 'the last quarter of the segment\nis worth 0.9 points',
        fontsize=7.4, color=MUTE)
ax.set_xlabel('segment seen by the decoder (%)')
ax.set_ylabel('eight-way accuracy (%)')
ax.set_xlim(20, 105); ax.set_ylim(30, 80)
ax.set_title('(b) What waiting longer buys', fontsize=9)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig(OUT + 'res_C_commit.png', bbox_inches='tight'); plt.close()
print('commit: n settled %d; settled by half %.0f%%; median commit_frac %.2f; accuracy by frac %s'
      % (len(sc), 100 * (sc.commit_frac <= .5).mean(), sc.commit_frac.median(),
         ', '.join(f'{f:.2f}:{m:.1f}' for f, m in zip(fr, mu))))
