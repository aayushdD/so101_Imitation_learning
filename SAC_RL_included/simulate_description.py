
#import many things

import argparse, os, sys, time, csv
from pathlib import Path

# importing xml.etree allows us to modify the xml file, we will add motors, cameras, lighting, cube , bin etc to the xml using mujoco. The modifications are 
# made in memory, meaning the original file isn't changed but the one loaded in the ram is changed when we attempt to use it.
import xml.etree.ElementTree as ET
import numpy as np
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as mj
import av
from PIL import Image,ImageDraw,ImageFont

#here is the curent folder.

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'.runtime'))
os.environ['HF_HUB_OFFLINE']='1'
TASK='Pick up the red cube and place it in the bin'
START=np.array([22.8,-99.58,99.73,75.74,-39.73,1.07])

def scene():
    xml=ET.parse(HERE/'arm.xml').getroot()
    xml.find('compiler').set('meshdir',str(HERE/'assets'))
    ET.SubElement(xml,'option',timestep=str(1/600),integrator='implicit',cone='elliptic')
    w=xml.find('worldbody')
    for g in w.iter('geom'):
        g.set('contype','2')
        g.set('conaffinity','1')
        if 'wrist_roll_follower' in g.get('mesh','') or 'jaw' in g.get('mesh',''):
            g.set('rgba','.11 .12 .14 1')
    act=ET.SubElement(xml,'actuator')
    for j,k in zip(w.iter('joint'),[35,45,35,18,10,8]):
        j.attrib.update(damping=str(k*.032),armature='.001',limited='true')
        ET.SubElement(act,'position',joint=j.get('name'),kp=str(k),forcelimited='true',forcerange='-2.8 2.8')
    ET.SubElement(w.find(".//body[@name='gripper_link']"),'camera',name='front',
                  pos='0 .052 .005',xyaxes='-1 0 0 0 -1 .24',fovy='64')
    ET.SubElement(w,'camera',name='side',pos='.63 -.55 .39',xyaxes='.77 .64 0 -.24 .29 .92',fovy='39')
    ET.SubElement(w,'light',pos='.1 -.3 1',dir='0 .3 -1',diffuse='.7 .7 .7')
    def box(parent,pos,size,color,**kw):
        ET.SubElement(parent,'geom',type='box',pos=pos,size=size,rgba=color,**kw)
    box(w,'.18 0 -.07','.52 .55 .025','.94 .92 .88 1')
    box(w,'0 0 -.025','.075 .065 .02','.24 .27 .30 1')
    for x,y,sx,sy in [(.2,.13,.06,.06)]:
        for sign in (-1,1):
            box(w,f'{x+sign*sx} {y} -.022',f'.003 {sy} .023','.12 .42 .56 1')
            box(w,f'{x} {y+sign*sy} -.022',f'{sx} .003 .023','.12 .42 .56 1')
    cube=ET.SubElement(w,'body',name='cube',pos='.17 -.02 -.030')
    ET.SubElement(cube,'freejoint')
    box(cube,'0 0 0','.015 .015 .015','.88 .025 .025 1',mass='.015',friction='1.3 .005 .001')
    return mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=390)
    p.add_argument('--live',action='store_true')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--chunk',type=int,default=50,choices=range(1,51))
    args=p.parse_args()
    if args.steps<1:p.error('steps must be positive')
    m=scene()
    d=mj.MjData(m)
    lo,hi=m.jnt_range[:6].T.copy()
    lo[5]=0
    lower=np.array([-100.]*5+[0.])
    scale=(hi-lo)/(100-lower)
    def target(u):return lo+(np.clip(u,lower,100)-lower)*scale
    d.qpos[:6]=d.ctrl[:]=target(START)
    mj.mj_forward(m,d)
    r=mj.Renderer(m,480,640)
    def render(cam):
        r.update_scene(d,camera=cam)
        return r.render().copy()
    def pair(rgb):
        im=Image.fromarray(np.hstack([render('side'),rgb]))
        draw=ImageDraw.Draw(im)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
        for x,label in [(12,f'SO-101   /   {d.time:.2f} s'),(652,'Wrist camera   /   jessi_clipped')]:
            draw.rectangle((x,12,x+285,44),fill='#142135')
            draw.text((x+9,17),label,font=font,fill='white')
        return np.array(im)
    if args.preview:
        Image.fromarray(pair(render('front'))).save(HERE/'preview.png')
        return
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    if args.live:import cv2
    torch.manual_seed(42)
    path=str(Path.home()/'project_files/jessi_clipped')
    policy=SmolVLAPolicy.from_pretrained(path).to('cuda').eval().requires_grad_(False)
    pre,post=make_pre_post_processors(policy.config,pretrained_path=path)
    out=HERE/time.strftime('run-%Y%m%d-%H%M%S')
    out.mkdir()
    print(out,flush=True)
    peak=-1
    with torch.inference_mode(), av.open(str(out/'rollout.mp4'),'w') as video, (out/'trace.csv').open('w') as f:
        stream=video.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1280,480,'yuv420p'
        stream.options={'preset':'veryfast','crf':'19'}
        log=csv.writer(f)
        log.writerow(['time']+[prefix+m.joint(i).name for prefix in ('state_','action_') for i in range(6)]+['cube_x','cube_y','cube_z'])
        for i in range(args.steps):
            rgb=render('front')
            state=lower+(d.qpos[:6]-lo)/scale
            if i%args.chunk==0:
                obs={'observation.images.front':torch.from_numpy(rgb).permute(2,0,1).float()/255,
                     'observation.state':torch.tensor(state,dtype=torch.float32),'task':TASK}
                plan=post(policy.predict_action_chunk(pre(obs)))[0].cpu().numpy()
                assert plan.shape==(50,6) and np.isfinite(plan).all()
                print(i,'state',state.round(1),'cube',d.qpos[6:9].round(3),flush=True)
            u=plan[i%args.chunk]
            log.writerow([d.time,*state,*u,*d.qpos[6:9]])
            frame=pair(rgb)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(frame,format='rgb24')):video.mux(pkt)
            if args.live:
                cv2.imshow('SO-101 | Q to stop',frame[:,:,::-1])
                if cv2.waitKey(1)&255 in (27,113):break
            d.ctrl[:]=target(u)
            mj.mj_step(m,d,nstep=20)
            mj.mj_forward(m,d)
            peak=max(peak,d.qpos[8])
        for pkt in stream.encode():video.mux(pkt)
    x,y,z=d.qpos[6:9]
    print('Peak rise (mm)',round((peak+.03)*1000,2),'Final cube center in bin:',abs(x-.2)<.057 and abs(y-.13)<.057 and -.045<z<0)
    if args.live:cv2.destroyAllWindows()
if __name__=='__main__':main()
