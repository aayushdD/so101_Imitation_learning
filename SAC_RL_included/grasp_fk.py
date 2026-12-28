"""Estimate pinch points from measured joint states, without stepping physics."""
import os
os.environ['MUJOCO_GL']='disable'
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from simulate import scene, mj, HERE

# 1. Use the exact same world and command scale as replay_red.py.
m = scene()
d = mj.MjData(m)
cube = d.qpos[6:9].copy()*1000
lo,hi = m.jnt_range[:6].T.copy()
lo[5] = 0
lower = np.array([-100.]*5+[0.])
scale = (hi-lo)/(100-lower)
root = Path.home()/'.cache/huggingface/lerobot/HenryZhang/Group11_data_1763075740.884942'
out = HERE/'grasp-analysis'
out.mkdir(exist_ok=True)
names = ['gripper_link','moving_jaw_so101_v1_link']

# 2. All geometry calculations below use mm. R maps local vectors into world axes.
def pose(name):
    body = d.body(name)
    return 1000*body.xpos, body.xmat.reshape(3,3).copy()

# Find the two inner surfaces in the zero-angle gripper frame, near the tips.
# MuJoCo centers mesh vertices at import, so use each geom's world transform.
mj.mj_forward(m,d)
origin,R = pose(names[0])
local = []
for name,mesh,side in zip(names,['wrist_roll_follower_so101_v1','moving_jaw_so101_v1'],[-1,1]):
    j = m.mesh(mesh).id
    g, = np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_dataid==j))
    start = m.mesh_vertadr[j]
    vertices = m.mesh_vert[start:start+m.mesh_vertnum[j]]
    world = 1000*(vertices@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])
    points = (world-origin)@R
    band = points[(points[:,2]>=-103)&(points[:,2]<=-97)]
    inner_x = side*np.min(side*band[:,0])
    pad = origin + R@np.array([inner_x, (band[:,1].min()+band[:,1].max())/2, -100])
    p,A = pose(name)
    local.append(A.T@(pad-p))  # save in each finger's OWN rigid frame

# 3. Forward kinematics. Only set joint angles, never motor targets.
def reconstruct(state):
    d.qpos[:6] = lo+(np.clip(state,lower,100)-lower)*scale
    mj.mj_forward(m,d)
    pads = []
    for name,offset in zip(names,local):
        p,A = pose(name)
        pads.append(p+A@offset)
    left,right = pads
    return np.r_[left,right,(left+right)/2,np.linalg.norm(right-left)]

np.set_printoptions(precision=2,suppress=True)
print('Cube center (mm)', cube, '  top Z',cube[2]+15)
for ep in range(3):
    rows = pq.read_table(root/'data',filters=[('episode_index','=',ep)]).sort_by('frame_index')
    assert set(rows['task_index'].to_pylist())=={0}
    states = np.array(rows['observation.state'].to_pylist())
    path = np.array([reconstruct(s) for s in states])
    # First settled reading four frames after closing below 13 from above 24.
    opened = np.flatnonzero(states[:,5]>24)[0]
    k = opened+np.flatnonzero(states[opened:,5]<13)[0]+4
    print('Episode',ep,'frame',k,'pinch XYZ and span (mm)',path[k,6:])
    header = 'frame,seconds,gripper_reading,fixed_x,fixed_y,fixed_z,moving_x,moving_y,moving_z,mid_x,mid_y,mid_z,span_mm'
    np.savetxt(out/f'episode-{ep}.csv',np.c_[rows['frame_index'].to_numpy(),rows['timestamp'].to_numpy(),states[:,5],path],delimiter=',',header=header,comments='',fmt='%.5f')
    if ep==0:
        f = k
        trace = path
        reconstruct(states[k])
        print('Angles (radians)',d.qpos[:6])
        print('Fixed, moving, midpoint, span',path[k])
        print('Offset from cube',path[k,6:9]-cube)
        print('Minimum midpoint Z during closure',path[198:215,8].min())
        for n,v in zip(names,local):
            print(n,'origin, rotation, local pad offset',*pose(n),v)

# 4. Compare the same frame in the dynamic replay, if present.
log = HERE/'red-episode-0/trace.csv'
if log.exists():
    replay = np.loadtxt(log,delimiter=',',skiprows=1)
    print('Dynamic replay frame',f,'pads, midpoint, span',reconstruct(replay[f,14:20]))

fig,axes = plt.subplots(1,2,figsize=(10,5),layout='constrained')
fig.suptitle(f'Episode 0   /   Frame {f}   /   {f/30:.2f} s',fontsize=16,weight='bold')
for ax,(a,b,title) in zip(axes,[(0,1,'From above'),(1,2,'Looking along X')]):
    ax.add_patch(Rectangle((cube[a]-15,cube[b]-15),30,30,fc='#f9d2c7',ec='#c44730',label='Simulated cube'))
    ax.plot(trace[198:f+1,6+a],trace[198:f+1,6+b],color='#098581',ls='--',label='Midpoint during closure')
    u,v = trace[f,:6].reshape(2,3)[:,[a,b]].T
    ax.plot(u,v,'o-',color='#173d60',ms=8,label='Finger pad samples')
    ax.scatter(u.mean(),v.mean(),s=85,c='#098581',edgecolors='white',zorder=5,label='Pinch midpoint')
    ax.set(xlabel='XYZ'[a]+' (mm)',ylabel='XYZ'[b]+' (mm)',title=title,xlim=(cube[a]-40,cube[a]+40),ylim=(cube[b]-29,cube[b]+34),aspect='equal')
    ax.set_axisbelow(True)
    ax.grid(color='#e6eaee')
    ax.spines[['right','top']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.savefig(out/'pinch.png',dpi=145)
