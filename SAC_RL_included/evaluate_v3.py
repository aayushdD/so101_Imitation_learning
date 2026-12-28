"""Use live SmolVLA and the same isolated FK observer for every policy."""
import os,sys,csv
os.environ['MUJOCO_GL']='egl'
from curriculum import verify,Base,SAC,ROOT,CACHE,HEADER,rollout,TEST,np,torch,w,params
from residual_lab import SAC as OriginalSAC
from PIL import Image,ImageDraw,ImageFont
import av

def load(agent,path):
    agent.pi.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    agent.pi.eval()
    return agent

def movie(cam,e,traces):
    font=ImageFont.truetype('DejaVuSans.ttf',19)
    best=int(np.argmax(traces['v3'][:,8]))
    with av.open(str(ROOT/f'scene-{e}.mp4'),'w') as video:
        stream=video.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1280,1056,'yuv420p'
        stream.options={'preset':'veryfast','crf':'19'}
        for i in range(len(traces['v3'])):
            im=Image.new('RGB',(1280,1056),'#102137')
            pen=ImageDraw.Draw(im)
            for j,(model,label) in enumerate(zip(['base','v1','v2','v3'],['SmolVLA','V1   Continuous','V2   Milestones','V3   Curriculum'])):
                x,y=(j%2)*640,(j//2)*528
                q=traces[model][i]
                im.paste(Image.fromarray(cam.render(q,'side')),(x,y+48))
                pen.text((x+14,y+11),f'{label}    /    {(i+1)/30:.2f} s    /    Rise {1000*q[8]+14:.0f} mm',font=font,fill='#78e4c4' if j==3 else 'white')
            if i==best:im.save(ROOT/f'scene-{e}.jpg',quality=92)
            for packet in stream.encode(av.VideoFrame.from_image(im)):video.mux(packet)
        for packet in stream.encode():video.mux(packet)

def main():
    agents={'base':None,'v1':load(OriginalSAC(),CACHE/'online-24.pt'),
            'v2':load(OriginalSAC(),ROOT.parent/'residual_v2/online-24.pt'),
            'v3':load(SAC(),ROOT/'actor-196.pt')}
    base=Base()
    with (ROOT/'evaluation.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['split','model']+HEADER)
        for e in TEST+[0,1]:
            traces={}
            for model,agent in agents.items():
                states=[]
                row=rollout(e,agent,base,record=states,version=3 if model=='v3' else 1)
                assert row[1]==0 and np.isfinite(states).all()
                traces[model]=np.array(states)
                writer.writerow(['test' if e in TEST else 'train',model,*row])
                print(model,*row,flush=True)
                f.flush()
            np.savez_compressed(ROOT/f'scene-{e}.npz',**traces)
    for e in ([0,1,21] if '--all' not in sys.argv else TEST+[0,1]):
        w.trial(params(e))
        movie(base,e,np.load(ROOT/f'scene-{e}.npz'))
    # Separate diagnostic. Human prefix events must never count as autonomous work.
    starts=verify()
    with (ROOT/'assisted.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['lesson','model']+HEADER)
        for e,handoffs in starts.items():
            for lesson,start in zip(['release','carry'],handoffs[:2]):
                for name in ['base','v3']:
                    row=rollout(e,agents[name],base,start=start)
                    writer.writerow([lesson,name,*row])
                    f.flush()
    # Exploratory follow-up: retry successful live training starts without noise.
    with (ROOT/'retry.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['training_episode','model']+HEADER)
        for row in csv.DictReader(open(ROOT/'train.csv')):
            if row['phase']!='live' or int(row['placed'])!=1:continue
            e=int(row['scene'])
            poses={}
            for name,agent in agents.items():
                states=[]
                values=rollout(e,agent,base,record=states,version=3 if name=='v3' else 1,
                               jitter=(float(row['dx_mm']),float(row['dy_mm'])))
                writer.writerow([row['episode'],name,*values])
                f.flush()
                poses[name]=np.array(states)
            label='retry-'+row['episode']
            np.savez_compressed(ROOT/f'scene-{label}.npz',**poses)
            movie(base,label,poses)
    del base.r
if __name__=='__main__':main()
