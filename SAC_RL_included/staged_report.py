"""Summarize physical outcomes independently of the two reward scales."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/robotics-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
root=Path(__file__).parent
out=root/'residual_v2'
frames={}
rows=[]
for label,folder in [('v1',root/'residual'),('v2',out)]:
    parts=[]
    for phase in ('warm','online'):
        df=pd.read_csv(folder/(phase+'.csv'))
        assert len(df)==(168 if phase=='warm' else 24)
        parts.append(df)
        row=dict(model=label,phase=phase,episodes=len(df),sustained_lifts=int((df.held_frames>=6).sum()),placements=df.placed.sum())
        if label=='v2':
            for event in ['reach','pinch','lift','over_bin','release']:
                row[event]=int((df[event]>=0).sum())
        rows.append(row)
    frames[label]=pd.concat(parts,ignore_index=True)
assert frames['v1'].scene.equals(frames['v2'].scene)
table=pd.DataFrame(rows)
table.to_csv(out/'summary.csv',index=False)
print(table.to_string(index=False))
fig,ax=plt.subplots(figsize=(10,4.4),layout='constrained')
ax.axvspan(168.5,192.5,color='#f5e7d5')
for key,label,color in [('v1','V1 · continuous reward','#146385'),('v2','V2 · staged reward','#b74c28')]:
    values=(frames[key].held_frames>=6).rolling(12).mean()*100
    ax.plot(np.arange(1,193),values,label=label,color=color,lw=2.3)
ax.set(xlim=(1,192.5),ylim=(-2,100),xlabel='Training episode',ylabel='Sustained lifts (%)')
ax.text(171,90,'Live plans',fontsize=9)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',alpha=.2)
ax.legend(frameon=False,loc='upper left',ncol=2)
ax.set_title('Sustained lifts during exploration   /   trailing 12 episodes',loc='left',weight='bold')
fig.savefig(out/'training.png',dpi=125)
