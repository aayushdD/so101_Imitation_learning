"""Summarize independently earned milestones. Prefix frames never count."""
from pathlib import Path
import pandas as pd
root=Path(__file__).parent/'residual_v3'
def summary(name,keys):
    t=pd.read_csv(root/(name+'.csv'))
    events=['reach','pinch','lift','over_bin','release']
    for field in events:
        t[field]=t[field].ge(t.handoff).astype(int)
    t['episodes']=1
    table=t.groupby(keys,sort=False)[['episodes']+events+['placed']].sum()
    table.to_csv(root/(name+'-summary.csv'))
    print(table)
for name,keys in [('train',['phase']),('evaluation',['split','model']),('assisted',['lesson','model'])]:
    if (root/(name+'.csv')).exists():summary(name,keys)
