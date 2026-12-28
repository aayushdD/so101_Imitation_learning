"""Paired live SmolVLA inference in reconstructed scenes. No cached actions."""
import os,sys
os.environ['MUJOCO_GL']='egl'
from residual_lab import Base,SAC,episode,TEST,HEADER,ROOT
import csv,torch,numpy as np,av
from PIL import Image,ImageDraw,ImageFont

def movie(base,e,traces,path):
    font=ImageFont.truetype('DejaVuSans.ttf',20)
    with av.open(str(path),'w') as vid:
        stream=vid.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1280,536,'yuv420p'
        stream.options={'preset':'veryfast','crf':'18'}
        for i,pair in enumerate(zip(*traces)):
            im=Image.new('RGB',(1280,536),'#122435')
            pen=ImageDraw.Draw(im)
            for j,q in enumerate(pair):
                x=j*640
                im.paste(Image.fromarray(base.render(q,'side')),(x,56))
                label=['SmolVLA','SmolVLA + residual SAC'][j]
                pen.text((x+16,14),f'{label}    /    Scene {e}    /    {(i+1)/30:.2f} s',fill='white',font=font)
            for packet in stream.encode(av.VideoFrame.from_image(im)):vid.mux(packet)
        for packet in stream.encode():vid.mux(packet)

if __name__=='__main__':
    agent=SAC()
    agent.pi.load_state_dict(torch.load(ROOT/'online-24.pt',map_location='cpu',weights_only=True))
    agent.pi.eval()
    base=Base()
    with (ROOT/'evaluation.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['split','controller']+HEADER)
        for e in TEST+[0,1]:
            pair=[]
            for model in [None,agent]:
                trace=[]
                row=episode(e,model,base,record=trace)
                pair.append(trace)
                values=['test' if e in TEST else 'train','hybrid' if model else 'base',*row]
                print(*values,flush=True)
                writer.writerow(values)
                f.flush()
            np.savez_compressed(ROOT/f'scene-{e}.npz',base=pair[0],hybrid=pair[1])
            if e in [21,0] or '--all-videos' in sys.argv:
                movie(base,e,pair,ROOT/f'scene-{e}.mp4')
    del base.r
