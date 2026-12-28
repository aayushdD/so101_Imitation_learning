"""Run two matched simulated trials with recorded commands and frozen SmolVLA."""
import os,sys,csv,argparse
os.environ['MUJOCO_GL']='egl'
import workspace_sweep as w
from simulate import TASK,HERE,mj
import av,torch,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

p=argparse.ArgumentParser()
p.add_argument('--chunk',type=int,default=50,choices=range(1,51))
args=p.parse_args()
out=HERE/f'policy-test-{args.chunk}'
out.mkdir(exist_ok=True)
path=str(Path.home()/'project_files/jessi_clipped')
policy=SmolVLAPolicy.from_pretrained(path).to('cuda').eval().requires_grad_(False)
pre,post=make_pre_post_processors(policy.config,pretrained_path=path)
w.firm()
view=mj.MjData(w.m)
renderer=mj.Renderer(w.m,480,640)
font=ImageFont.truetype('DejaVuSans.ttf',21)
def camera(q,name):
    view.qpos[:]=q
    mj.mj_forward(w.m,view)
    renderer.update_scene(view,camera=name)
    return renderer.render().copy()

@torch.inference_mode()
def run(e):
    params=('arm_only',-29,30,-6,-5,e)
    replay=[]
    result=w.trial(params,lambda *_: replay.append(w.d.qpos.copy()))
    assert result[11]==1
    torch.manual_seed(42)
    policy.reset()
    plan=None
    with av.open(str(out/f'episode-{e}.mp4'),'w') as video,(out/f'trace-{e}.csv').open('w') as f:
        stream=video.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1920,536,'yuv420p'
        stream.options={'preset':'veryfast','crf':'18'}
        log=csv.writer(f)
        log.writerow(['frame']+[prefix+w.m.joint(j).name for prefix in ['state_','action_'] for j in range(6)]+['cube_x','cube_y','cube_z'])
        def control(i,state):
            nonlocal plan
            if i%args.chunk==0:
                rgb=camera(w.d.qpos,'front')
                obs={'observation.images.front':torch.from_numpy(rgb).permute(2,0,1).float()/255,
                     'observation.state':torch.tensor(state,dtype=torch.float32),'task':TASK}
                plan=post(policy.predict_action_chunk(pre(obs)))[0].cpu().numpy()
                assert plan.shape==(50,6) and np.isfinite(plan).all()
            u=plan[i%args.chunk]
            log.writerow([i,*state,*u,*w.d.qpos[6:9]])
            return u
        def draw(i,rise,grasp):
            frame=Image.new('RGB',(1920,536),'#102137')
            pen=ImageDraw.Draw(frame)
            for j,(q,cam,title) in enumerate([(replay[i],'side',f'Episode {e}    /    Recorded commands'),(w.d.qpos,'side',f'jessi_clipped    /    {w.d.time:.2f} s'),(w.d.qpos,'front','Policy wrist camera')]):
                frame.paste(Image.fromarray(camera(q,cam)),(j*640,56))
                pen.text((j*640+18,14),title,font=font,fill='white')
            if i==232:frame.save(out/f'frame-{e}.jpg',quality=92)
            for packet in stream.encode(av.VideoFrame.from_image(frame)):video.mux(packet)
        predicted=w.trial(params,draw,control)
        for packet in stream.encode():video.mux(packet)
    return result,predicted
with (out/'results.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow('controller mapping table size dx dy episode x y peak_mm both_frames held_frames placed final_x final_y final_z'.split())
    for e in [0,1]:
        for name,row in zip(['replay','jessi_clipped'],run(e)):
            writer.writerow([name,*row])
            print(e,name,*row[8:],flush=True)
del renderer  # Release EGL while the graphics library is still loaded.
