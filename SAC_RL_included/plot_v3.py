"""Two views of full-start training. Exclude all assisted starts."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/robotics-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
root=Path(__file__).parent/'residual_v3'
data=pd.read_csv(root/'train.csv')
assert len(data)==196
fig,axs=plt.subplots(2,1,figsize=(10,6),layout='constrained')
for ax,phase,color,title in zip(axs,['cached','live'],['#3475a7','#0b8077'],['Cached SmolVLA plans','Live SmolVLA predictions']):
    t=data[data.phase==phase]
    h=t.held_frames>=6
    placed=t.placed==1
    ax.bar(t.episode,t.peak_mm,color='#c3d0d9',label='No sustained lift')
    ax.bar(t.episode[h],t.peak_mm[h],color=color,label='Sustained lift')
    ax.scatter(t.episode[placed],t.peak_mm[placed],s=110,marker='*',color='#d87112',label='Placement',zorder=3)
    ax.set_title(f'{title}    /    {h.sum()} lifts, {placed.sum()} placements in {len(t)} episodes',loc='left',weight='bold',fontsize=11)
    ax.spines[['top','right']].set_visible(False)
    ax.set(ylabel='Peak rise (mm)',ylim=(0,max(125,data[data.handoff==0].peak_mm.max()*1.13)),xlim=(t.episode.min()-1,t.episode.max()+1))
    ax.grid(axis='y',alpha=.17)
axs[1].set_xlabel('Training episode with exploration')
fig.legend(*axs[1].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.savefig(root/'full-starts.png',dpi=130)
