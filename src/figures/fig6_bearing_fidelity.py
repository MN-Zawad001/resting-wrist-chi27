"""Figure 6 (res_C_fidelity.png): decoded vs drawn bearing and the angular-tolerance curve (Section 5.2).

(a) One point per stroke from angle_regression.csv (bearing_timing_identity.py). (b) Share of strokes
within each tolerance for the learned decoder and for the geometry-only decoder (err_ang_geo in
a1_continuous_predictions.csv from continuous_decoders.py). Writes outputs/figures/res_C_fidelity.png:
python3 fig6_bearing_fidelity.py
"""
import _setup  # noqa: F401
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import paths
D = os.path.join(paths.out_dir('results', 'bearing_timing_identity'), ''); OUT = os.path.join(paths.out_dir('figures'), '')
ACCENT='#1E6696'; DIAG='#B06628'; MUTE='#8C8C8C'; INK='#333333'
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#bbbbbb','axes.linewidth':.7,
    'figure.dpi':200,'text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK})
a=pd.read_csv(D+'angle_regression.csv')
fig,axes=plt.subplots(1,2,figsize=(7.0,3.1))
ax=axes[0]
ax.scatter(a.drawn_ang,a.pred_ang,s=1.6,color=ACCENT,alpha=.16,lw=0)
ax.plot([-180,180],[-180,180],color=DIAG,lw=1.3,ls='--')
ax.set_xlim(-180,180); ax.set_ylim(-180,180); ax.set_aspect('equal')
ax.set_xticks([-180,-90,0,90,180]); ax.set_yticks([-180,-90,0,90,180])
ax.set_xlabel('drawn bearing ($\\degree$)'); ax.set_ylabel('decoded bearing ($\\degree$)')
ax.set_title('(a) One point per stroke',fontsize=9)
ax.spines[['top','right']].set_visible(False)
ax=axes[1]
# absolute geometry-only bearing error in degrees, one value per stroke
geo=pd.read_csv(os.path.join(paths.out_dir('results', 'continuous_decoders'), 'a1_continuous_predictions.csv'))['err_ang_geo'].values
xs=np.linspace(0,90,400); ys=[100*(a.abs_err<=t).mean() for t in xs]
gy=[100*(geo<=t).mean() for t in xs]
ax.plot(xs,gy,color=MUTE,lw=1.5,ls=(0,(4,2)),label='geometry alone, no training')
ax.plot(xs,ys,color=ACCENT,lw=2,label='decoded')
ax.fill_between(xs,gy,ys,color=ACCENT,alpha=.10)
for t,lab in [(10,'29%'),(30,'68%'),(45,'82%')]:
    v=100*(a.abs_err<=t).mean()
    ax.plot([t,t],[0,v],color=DIAG,lw=1,ls='--'); ax.plot(t,v,'o',color=DIAG,ms=4.5)
    ax.annotate(f'{lab} within {t}$\\degree$',(t,v),textcoords='offset points',
                xytext=(6,-13),fontsize=8,color=DIAG)
ax.axvline(22.5,color=MUTE,lw=.9,ls=':')
ax.text(24,97,'half-sector of an\neight-way vocabulary',fontsize=7.2,color=MUTE,va='top')
ax.set_xlabel('angular tolerance ($\\degree$)'); ax.set_ylabel('strokes decoded within (%)')
ax.set_xlim(0,90); ax.set_ylim(0,100)
ax.set_title('(b) How fine a control, at what yield',fontsize=9)
ax.spines[['top','right']].set_visible(False)
h,l=ax.get_legend_handles_labels()
ax.legend(h[::-1],l[::-1],loc='lower right',frameon=False,fontsize=7.4,
          handlelength=2.2,borderaxespad=.4,labelspacing=.35)
plt.tight_layout(); plt.savefig(OUT+'res_C_fidelity.png',bbox_inches='tight'); plt.close()
print('fidelity figure written; median %.2f, within 10/30/45 = %.0f/%.0f/%.0f'
      %(a.abs_err.median(),*[100*(a.abs_err<=t).mean() for t in (10,30,45)]))
print('  geometric baseline median %.1f, within 22.5 = %.1f%%'%(np.median(geo),100*(geo<=22.5).mean()))
