"""Run all three controllers under the same evaluator, using live camera feedback."""
import os,sys,csv
os.environ['MUJOCO_GL']='egl'
from staged_sac import Base,episode,SAC,ROOT,CACHE,HEADER,TEST,torch,np
from PIL import Image, ImageDraw, ImageFont
import av

def video(base,e,traces):
    font=ImageFont.truetype('DejaVuSans.ttf',21)
    with av.open(str(ROOT/f'scene-{e}.mp4'),'w') as out:
        stream=out.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1920,536,'yuv420p'
        stream.options={'preset':'veryfast','crf':'18'}
        peak=np.argmax(np.asarray(traces[-1])[:,8])
        for i,poses in enumerate(zip(*traces)):
            im=Image.new('RGB',(1920,536),'#102137')
            draw=ImageDraw.Draw(im)
            for j,(label,q) in enumerate(zip(['SmolVLA','Residual SAC v1','Staged SAC v2'],poses)):
                im.paste(Image.fromarray(base.render(q,'side')),(640*j,56))
                draw.text((640*j+14,14),f'{label}    /    Scene {e}    /    {(i+1)/30:.2f} s',font=font,fill='white')
            if i==peak:im.save(ROOT/f'scene-{e}-peak.jpg',quality=92)
            for packet in stream.encode(av.VideoFrame.from_image(im)):out.mux(packet)
        for packet in stream.encode():out.mux(packet)

def load(folder):
    agent=SAC()
    agent.pi.load_state_dict(torch.load(folder/'online-24.pt',weights_only=True,map_location='cpu'))
    agent.pi.eval()
    return agent

if __name__=='__main__':
    models={'base':None,'v1':load(CACHE),'v2':load(ROOT)}
    base=Base()
    with (ROOT/'evaluation.csv').open('w') as f:
        log=csv.writer(f)
        log.writerow(['split','controller']+HEADER)
        for e in TEST+[0,1]:
            traces={}
            for name,agent in models.items():
                traces[name]=[]
                row=episode(e,agent,base,record=traces[name])
                values=['test' if e in TEST else 'train',name,*row]
                log.writerow(values)
                f.flush()
                print(*values,flush=True)
            np.savez_compressed(ROOT/f'scene-{e}.npz',**traces)
            if e in (1,21) or '--all-videos' in sys.argv:
                video(base,e,list(traces.values()))
    del base.r
