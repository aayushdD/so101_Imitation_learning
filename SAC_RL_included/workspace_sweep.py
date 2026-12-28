"""Phase 2. Open-loop physics, no policy or hardware. Distances in mm."""
import sys,os,csv,itertools,multiprocessing as mp
if '--movie' not in sys.argv: os.environ.setdefault('MUJOCO_GL','disable')
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from simulate import HERE,scene,mj
out=HERE/'phase2'
out.mkdir(exist_ok=True)
root=Path.home()/'.cache/huggingface/lerobot/HenryZhang/Group11_data_1763075740.884942'
t=pq.read_table(root/'data',filters=[('task_index','=',0)]).sort_by([('episode_index','ascending'),('frame_index','ascending')])
ep=np.array(t['episode_index'])
a=np.array(t['action'].to_pylist())
s=np.array(t['observation.state'].to_pylist())
points={(r['model'],int(r['episode'])):np.array([float(r[k]) for k in ('x_mm','y_mm')]) for r in csv.DictReader(open(HERE/'calibration-audit/pinches.csv'))}
m=scene()
d=mj.MjData(m)
lo,hi=m.jnt_range[:6].T.copy()
lo[5]=0
lower=np.array([-100]*5+[0])
base=(hi-lo)/(100-lower)
gains={'baseline':(base,lo-lower*base),
       'arm_only':(np.r_[np.array([2083,2366,2184,2333,4095])*2*np.pi/4096/200,base[-1]],np.deg2rad([0,3.97,.56,-6.73,2.95,0]))}
boxes=np.flatnonzero((m.geom_bodyid==0)&(m.geom_type==mj.mjtGeom.mjGEOM_BOX))
table,mount,*walls=boxes
original=m.geom_pos.copy()
cube=m.body('cube').geomadr[0]
fixed,moving=[m.body(n).id for n in ['gripper_link','moving_jaw_so101_v1_link']]
def trial(params,draw=None,controller=None):
    label,height,size,dx,dy,e=params
    gain,bias=gains[label]
    def target(u):return np.clip(np.clip(u,lower,100)*gain+bias,lo,hi)
    # Static box centers in MuJoCo 2.3.7. Keep bin on table and mount top fixed.
    m.geom_pos[boxes,2]=original[boxes,2]+(height+45)/1000
    m.geom_pos[mount,2]=(height-5)/2000
    m.geom_size[mount,2]=(-5-height)/2000
    m.geom_size[cube]=size/2000
    m.geom_rbound[cube]=np.sqrt(3)*size/2000
    m.body_inertia[m.body('cube').id]=.015*(size/1000)**2/6
    mj.mj_resetData(m,d)
    d.qpos[:6]=d.ctrl[:]=target(s[ep==e][0])
    x,y=points[label,e]+[dx,dy]
    z=height+size/2
    d.qpos[6:9]=np.array([x,y,z])/1000
    mj.mj_forward(m,d)
    assert np.isclose(d.geom_xpos[table,2]+m.geom_size[table,2],height/1000)
    peak=streak=held=both=0
    commands=target(a[ep==e]) if controller is None else range(int((ep==e).sum()))
    for i,u in enumerate(itertools.chain(commands,itertools.repeat(commands[-1],30))):
        if controller is not None:
            if i<len(commands):
                u=target(controller(i,(d.qpos[:6]-bias)/gain))
                last=u
            else:u=last
        d.ctrl[:]=u
        mj.mj_step(m,d,nstep=20)
        rise=1000*d.qpos[8]-z
        peak=max(peak,rise)
        touching=set()
        for c in d.contact:
            if c.geom1==cube:touching.add(m.geom_bodyid[c.geom2])
            if c.geom2==cube:touching.add(m.geom_bodyid[c.geom1])
        grasp=fixed in touching and moving in touching
        both+=int(grasp)
        streak=streak+1 if grasp and rise>=20 else 0
        held=max(held,streak)
        if draw:draw(i,rise,grasp)
    X,Y,Z=d.qpos[6:9]*1000
    # Require whole rotated cube inside the bin footprint, resting, released.
    ext=abs(d.xmat[m.body('cube').id].reshape(3,3)).sum(1)*size/2
    placed=held>=6 and abs(X-200)+ext[0]<57 and abs(Y-130)+ext[1]<57 and abs(Z-height-ext[2])<2 and np.linalg.norm(d.qvel[6:9])<.01 and not touching.intersection([fixed,moving])
    return [*params,round(x,2),round(y,2),round(peak,2),both,held,int(placed),*np.round([X,Y,Z],2)]

def batch(name,jobs):
    with (out/(name+'.csv')).open('w') as f,mp.get_context('fork').Pool(6) as pool:
        w=csv.writer(f)
        w.writerow('mapping table size dx dy episode x y peak both_frames held_frames placed final_x final_y final_z'.split())
        for row in pool.imap(trial,jobs):
            w.writerow(row)
            f.flush()

def firm():
    # Test firmer contact response at fingertips; keep friction coefficients unchanged.
    m.opt.impratio=10
    for g in np.flatnonzero(np.isin(m.geom_bodyid,[fixed,moving])):
        m.geom_priority[g]=1
        m.geom_solref[g]=[.005,1.]
        m.geom_condim[g]=4
        m.geom_friction[g]=[1.3,.005,.001]

def movie(params):
    import av
    from PIL import Image,ImageDraw,ImageFont
    r=mj.Renderer(m,480,640)
    view=mj.MjData(m)
    with av.open(str(out/'placement.mp4'),'w') as video:
        stream=video.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1280,536,'yuv420p'
        stream.options={'crf':'18','preset':'veryfast'}
        font=ImageFont.truetype('DejaVuSans.ttf',20)
        def draw(i,rise,grasp):
            view.qpos[:]=d.qpos
            mj.mj_forward(m,view)
            im=Image.new('RGB',(1280,536),'#132336')
            for x,cam in [(0,'side'),(640,'front')]:
                r.update_scene(view,camera=cam)
                im.paste(Image.fromarray(r.render()),(x,56))
            ImageDraw.Draw(im).text((15,14),f'MuJoCo   /   Episode {params[-1]}      {d.time:.2f} s        Cube rise   {rise:.0f} mm                Wrist camera       Both fingers touching   {"yes" if grasp else "no"}',font=font,fill='white')
            if i in [210,232,300]:im.save(out/f'frame-{i}.jpg',quality=92)
            for pkt in stream.encode(av.VideoFrame.from_image(im)):video.mux(pkt)
        print(trial(params,draw))
        for pkt in stream.encode():video.mux(pkt)

def rank(name):
    from collections import defaultdict
    stats=defaultdict(lambda:np.zeros(3))
    for r in csv.DictReader(open(out/(name+'.csv'))):
        k=(r['mapping'],*[int(r[c]) for c in ['table','size','dx','dy']])
        stats[k]+=[int(r['placed']),int(r['held_frames'])>=6,int(r['held_frames'])]
    return sorted(stats,key=lambda k:tuple(stats[k]),reverse=True)
def shortlist():
    order=rank('firm')
    return [k for label in gains for k in [p for p in order if p[0]==label][:4]]

if __name__=='__main__':
    if '--movie' in sys.argv:
        firm()
        movie(('arm_only',-29,30,-6,-5,0))
    elif '--sweep' in sys.argv:
        batch('screen',itertools.product(gains,[-45,-38,-32,-26,-20,-14],[30],[0],[-6,0,6],[0,1,2,3]))
        batch('grid',itertools.product(gains,[-35,-29,-23,-17],[25,30,35],[-10,0,10],[-5,0,5],[0,1,2,3]))
        firm()
        batch('firm',itertools.product(gains,[-35,-29,-23,-17],[30],[-6,0,6],[-5,0,5],[0,1,2,3]))
        batch('fit',[(*k,e) for k in shortlist() for e in range(20)])
        batch('validation',[(*rank('fit')[0],e) for e in range(20,30)])
    else:
        params=('arm_only',-29,30,-6,-5,0)
        print('Original contacts:',trial(params))
        firm()
        print('Firmer contacts:',trial(params))
