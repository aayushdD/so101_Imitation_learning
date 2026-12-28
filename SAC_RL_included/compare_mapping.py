"""Offline FK and replay comparison. No changes to simulate.py or robot files."""
import os
os.environ['MUJOCO_GL']='disable'
import csv
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from simulate import scene,mj,HERE

root=Path.home()/'.cache/huggingface/lerobot/HenryZhang/Group11_data_1763075740.884942'
t=pq.read_table(root/'data',filters=[('task_index','=',0)]).sort_by([('episode_index','ascending'),('frame_index','ascending')])
s=np.array(t['observation.state'].to_pylist())
a=np.array(t['action'].to_pylist())
ep=np.array(t['episode_index'])
out=HERE/'calibration-audit'
out.mkdir(exist_ok=True)
m=scene()
d=mj.MjData(m)
lo,hi=m.jnt_range[:6].T.copy()
lo[5]=0
lower=np.array([-100]*5+[0])
base=(hi-lo)/(100-lower)
zero=lo-lower*base
# Recovered normalization spans. The gripper also admits a doubled span.
scale=np.array([2083,2366,2184,2333,4095,1495])*2*np.pi/4096/(100-lower)
# Same local pad points (mm) as grasp_fk.py, rounded to 0.01 mm.
pads=[('gripper_link',[-7.9,-.15,-100]),('moving_jaw_so101_v1_link',[-12.3,-76.6,18.9])]
def pinch(q):
    d.qpos[:6]=q
    mj.mj_kinematics(m,d)
    p=[1000*d.body(n).xpos+d.body(n).xmat.reshape(3,3)@v for n,v in pads]
    return np.r_[np.mean(p,axis=0),np.linalg.norm(p[0]-p[1])]

# Use first closing crossing plus four frames. These are grasp candidates.
frames=[]
for e in range(30):
    g=s[ep==e,5]
    k=np.flatnonzero((g[1:]<13)&(g[:-1]>=13))[0]+5
    frames.append(np.flatnonzero(ep==e)[k])
frames=np.array(frames)
# Video review: 23 succeeds on retry, 26 fails. Keep 26 in limit checks only.
frames[23]=np.flatnonzero(ep==23)[278]
train=ep<20
def fk(idx,gain,bias):
    return np.array([pinch(q) for q in np.clip(s[idx]*gain+bias,lo,hi)])

# Fit a small change in zero angles on 0-19 only. Penalize variation in
# pinch height, not absolute height. Assume 30 mm separation as a proxy.
# Joint limits constrain offsets. A 5 degree prior discourages large shifts.
def fit(gain):
    raw=s[train]*gain
    lb=np.maximum(lo-raw.min(0),zero-np.deg2rad(15))
    ub=np.minimum(hi-raw.max(0),zero+np.deg2rad(15))
    def residual(b):
        xyzg=fk(frames[:20],gain,b)
        z=xyzg[:,2]
        return np.r_[(z-np.mean(z))/3,(xyzg[:,3]-30)/3,(b-zero)/np.deg2rad(5)]
    res=least_squares(residual,np.clip(zero,lb,ub),bounds=(lb,ub),loss='soft_l1')
    assert res.success
    return res.x

# Replay identical episode 0 commands, starting from the first observation.
def replay(gain,bias):
    mj.mj_resetData(m,d)
    def target(u):
        return np.clip(np.clip(u,lower,100)*gain+bias,lo,hi)
    d.qpos[:6]=d.ctrl[:]=target(s[0])
    mj.mj_forward(m,d)
    peak=d.qpos[8]
    for u in a[ep==0]:
        d.ctrl[:]=target(u)
        mj.mj_step(m,d,nstep=20)
        mj.mj_forward(m,d)
        peak=max(peak,d.qpos[8])
    x,y,z=d.qpos[6:9]
    return (peak+.03)*1000,abs(x-.2)<.057 and abs(y-.13)<.057 and -.045<z<0

models={'baseline':(base,zero),'scaled':(scale,zero)}
for factor in [1,2]:
    gain=scale.copy()
    gain[-1]*=factor
    models['fit_'+str(1495*factor)]=(gain,fit(gain))
hybrid=scale.copy()
hybrid[-1]=base[-1]
hybrid_bias=models["fit_1495"][1].copy()
hybrid_bias[-1]=0
models["arm_only"]=(hybrid,hybrid_bias)
with (out/'comparison.csv').open('w') as file,(out/'pinches.csv').open('w') as detail:
    w=csv.writer(file)
    c=csv.writer(detail)
    c.writerow(['model','episode','frame','x_mm','y_mm','z_mm','gap_mm','lift_after_30_frames_mm'])
    w.writerow(['model','split','height_sd_mm','mean_height_mm','mean_gap_mm','frames_outside_limits_pct','median_lift_mm','episode0_peak_mm','episode0_bin'])
    for label,(gain,bias) in models.items():
        print(label,'zero deg',np.degrees(bias).round(2))
        points=fk(frames,gain,bias)
        lift=fk(frames+30,gain,bias)[:,2]-points[:,2]
        peak,success=replay(gain,bias)
        for i,p in enumerate(points):
            c.writerow([label,i,frames[i]-np.flatnonzero(ep==i)[0],*p,lift[i]])
        for split,mask,sl in [('fit',train,slice(0,20)),('holdout',~train,np.array([20,21,22,23,24,25,27,28,29]))]:
            q=s[mask]*gain+bias
            bad=np.any((q<lo-1e-8)|(q>hi+1e-8),axis=1)
            z=points[sl,2]
            row=[label,split,*np.round([z.std(),z.mean(),points[sl,3].mean(),100*bad.mean(),np.median(lift[sl]),peak],2),success]
            w.writerow(row)
            print(*row)

# One-at-a-time sign checks around the baseline reference. A sign reversal
# with the same movement arc cannot identify an absolute frame by itself.
with (out/'direction-check.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['reversed_joint','median_rise_mm','median_gap_change_mm','median_pinch_x_mm','median_z_mm'])
    for j in range(-1,6):
        gain=base.copy()
        if j>=0:gain[j]*=-1
        p=fk(frames[:20],gain,zero)
        later=fk(frames[:20]+30,gain,zero)
        before=fk(frames[:20]-15,gain,zero)
        row=[m.joint(j).name if j>=0 else 'none',*np.round(np.median([later[:,2]-p[:,2],p[:,3]-before[:,3],p[:,0],p[:,2]],axis=1),2)]
        print(*row)
        w.writerow(row)
