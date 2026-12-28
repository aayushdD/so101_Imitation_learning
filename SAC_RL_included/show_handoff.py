"""Separate illustrative rerun: identical recorded prefix, then fresh policy calls."""
from evaluate_v3 import Base,SAC,load,ROOT,rollout,np,av,Image,ImageDraw,ImageFont
def main():
    base=Base()
    actor=load(SAC(),ROOT/'actor-196.pt')
    traces=[]
    for agent in (None,actor):
        trace=[]
        print(rollout(0,agent,base,start=238,record=trace))
        traces.append(trace)
    assert np.array_equal(traces[0][:238],traces[1][:238])
    font=ImageFont.truetype('DejaVuSans.ttf',21)
    with av.open(str(ROOT/'handoff.mp4'),'w') as out:
        stream=out.add_stream('libx264',rate=30)
        stream.width,stream.height,stream.pix_fmt=1280,536,'yuv420p'
        stream.options={'preset':'veryfast','crf':'18'}
        for i,pair in enumerate(zip(*traces)):
            im=Image.new('RGB',(1280,536),'#102137')
            draw=ImageDraw.Draw(im)
            for j,q in enumerate(pair):
                im.paste(Image.fromarray(base.render(q,'side')),(640*j,56))
                label='Recorded demonstration' if i<238 else ['SmolVLA','SmolVLA + SAC v3'][j]
                if i>=338:label+='   /   settling'
                draw.text((640*j+16,14),f'{label}     {(i+1)/30:.2f} s',font=font,fill='white')
            for packet in stream.encode(av.VideoFrame.from_image(im)):out.mux(packet)
        for packet in stream.encode():out.mux(packet)
    del base.r
if __name__=='__main__':main()
