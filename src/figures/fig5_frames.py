"""Figure 5 (res_C_frames.png): each participant's calibration frame (Section 5.1).

One faint lattice per session from the touch endpoints in gesture_kinematics.csv (stroke_kinematics.py),
sessions translation-aligned; filled dots are the pooled targets, the dashed line is the tablet
horizontal and the orange segment the participant's middle-row axis, labeled with its mean rotation.
Writes outputs/figures/res_C_frames.png: python3 fig5_frames.py
"""
import _setup  # noqa: F401
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from matplotlib.gridspec import GridSpec
import paths

D = os.path.join(paths.out_dir('results', 'stroke_kinematics'), ''); OUT = os.path.join(paths.out_dir('figures'), '')
ACCENT='#1E6696'; DIAG='#B06628'; MUTE='#8C8C8C'; INK='#333333'
plt.rcParams.update({'font.size':9,'figure.dpi':200,'text.color':INK})

K = pd.read_csv(D+'gesture_kinematics.csv')
# participant folders carry the paper IDs (P01); panels are labeled P1 ... P16
key = pd.DataFrame({'subject': sorted(K.subject.unique()),
                    'anon': ['P%d' % int(s[1:]) for s in sorted(K.subject.unique())]})
K['P'] = K.subject.map(dict(zip(key.subject, key.anon)))
ORDER = sorted(K.P.unique(), key=lambda p: int(p[1:]))
pts = pd.concat([
    K[['P','session','from_dot','start_x','start_y']].rename(
        columns={'from_dot':'dot','start_x':'x','start_y':'y'}),
    K[['P','session','to_dot','end_x','end_y']].rename(
        columns={'to_dot':'dot','end_x':'x','end_y':'y'})])
sc = pts.groupby(['P','session'])[['x','y']].median().rename(columns={'x':'sx','y':'sy'})
wc = pts.groupby('P')[['x','y']].median().rename(columns={'x':'wx','y':'wy'})
p2 = pts.join(sc,on=['P','session']).join(wc,on='P')
p2['ax'] = p2.x-p2.sx+p2.wx; p2['ay'] = p2.y-p2.sy+p2.wy      # translation-aligned
dot_w = p2.groupby(['P','dot'])[['ax','ay']].median()
dot_s = p2.groupby(['P','session','dot'])[['ax','ay']].median()
SP = {}
for p,g in dot_w.groupby(level=0):
    v = g.values
    SP[p] = float(np.median([min(np.hypot(*(v[i]-v[j])) for j in range(len(v)) if j!=i)
                             for i in range(len(v))]))
ROWS = [['Top Left','Top Center','Top Right'],
        ['Middle Left','Center','Middle Right'],
        ['Bottom Left','Bottom Center','Bottom Right']]
COLS = [[r[i] for r in ROWS] for i in range(3)]
rot = []
for (p,s),g in dot_s.groupby(level=[0,1]):
    d = {k[2]:(r.ax,r.ay) for k,r in g.iterrows()}
    if 'Middle Left' in d and 'Middle Right' in d:
        v = np.array(d['Middle Right'])-np.array(d['Middle Left'])
        rot.append((p,s,np.degrees(np.arctan2(-v[1],v[0]))))
_R = pd.DataFrame(rot,columns=['P','session','rot'])
rot_mean = _R.groupby('P').rot.mean(); rot_sd = _R.groupby('P').rot.std()
nsess = _R.groupby('P').size()

fig = plt.figure(figsize=(7.0,6.9))
gs = GridSpec(4,4,figure=fig,hspace=.16,wspace=.12)

for i,p in enumerate(ORDER):
    ax = fig.add_subplot(gs[i//4, i%4]); sp = SP[p]
    cxw,cyw = wc.loc[p,'wx'], wc.loc[p,'wy']
    T = lambda d,f: ((d[f][0]-cxw)/sp, -(d[f][1]-cyw)/sp)
    for s,g in dot_s.loc[p].groupby(level=0):
        d = {k[1]:(r.ax,r.ay) for k,r in g.iterrows()}
        for line in ROWS+COLS:
            if all(n in d for n in line):
                xy = [T(d,n) for n in line]
                ax.plot([q[0] for q in xy],[q[1] for q in xy],
                        color=ACCENT,lw=.7,alpha=.38,zorder=2,solid_capstyle='round')
    dw = {k:(r.ax,r.ay) for k,r in dot_w.loc[p].iterrows()}
    xy = np.array([T(dw,n) for n in dw])
    ax.scatter(xy[:,0],xy[:,1],s=15,color='#222222',zorder=6,lw=0)
    r = rot_mean[p]; strong = abs(r)>=25
    ax.plot([-1.62,1.62],[0,0],color='#9a9a9a',lw=1.0,ls=(0,(4,2)),zorder=4)
    if all(n in dw for n in ('Middle Left','Middle Right')):
        a,b = T(dw,'Middle Left'), T(dw,'Middle Right')
        ax.plot([a[0],b[0]],[a[1],b[1]],color=DIAG,lw=1.8,zorder=5,solid_capstyle='round')
    if strong:
        ax.add_patch(Wedge((0,0),.50,0,r,facecolor=DIAG,alpha=.18,lw=0,zorder=3))
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-1.72,1.72); ax.set_ylim(-1.72,1.72)
    bb = dict(facecolor='white',edgecolor='none',pad=1.4,alpha=.8)
    ax.text(.04,.965,p,transform=ax.transAxes,va='top',fontsize=8.5,color=INK,
            weight='bold' if strong else 'normal',bbox=bb,zorder=8)
    ax.text(.96,.965,f'{r:+.0f}$\\degree$',transform=ax.transAxes,va='top',ha='right',
            fontsize=8,color=DIAG if strong else MUTE,
            weight='bold' if strong else 'normal',bbox=bb,zorder=8)
    ax.text(.96,.845,f'$\\pm${rot_sd[p]:.1f}$\\degree$ · {nsess[p]} sess.',
            transform=ax.transAxes,va='top',ha='right',fontsize=6.6,color=MUTE,
            bbox=bb,zorder=8)
    for s_ in ax.spines.values(): s_.set_color('#cccccc')

plt.savefig(OUT+'res_C_frames.png',bbox_inches='tight'); plt.close()
print('res_C_frames written')
