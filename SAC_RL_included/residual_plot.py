from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg'
os.environ.setdefault('MPLCONFIGDIR','/tmp/robotics-mpl')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).parent/'residual'
df=pd.concat([pd.read_csv(root/(s+'.csv')) for s in ('warm','online')],ignore_index=True)
fig,axes=plt.subplots(2,1,figsize=(10,5.5),layout='constrained',sharex=True)
for ax,values,label in zip(axes,[df['return'],df.held_frames.ge(6).astype(float)*100],['Episode return','Sustained lifts (%)']):
    x=1+np.arange(len(df))
    ax.axvspan(168.5,192.5,color='#f5dfc6')
    if ax==axes[0]:ax.scatter(x,values,s=10,color='#bdccdb')
    ax.plot(x,values.rolling(12).mean(),lw=2.2,color='#00756c')
    ax.set_ylabel(label)
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(.5,192.5)
axes[0].set_title('Residual SAC   /   12-episode moving average',loc='left',fontweight='bold')
axes[0].text(3,0.91,'Cached plans',transform=axes[0].get_xaxis_transform())
axes[0].text(170,0.91,'Live plans',transform=axes[0].get_xaxis_transform())
axes[1].set_ylim(-3,103)
axes[1].set_xlabel('Training episode with exploration')
fig.savefig(root/'training.png',dpi=130)
for name,t in [('cached',df.iloc[:168]),('online',df.iloc[168:])]:
    print(name,len(t),t['return'].mean(),(t.held_frames>=6).sum(),t.placed.sum(),t.peak_mm.max())
