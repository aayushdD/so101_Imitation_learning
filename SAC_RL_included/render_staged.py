"""Render an existing paired evaluation without running another trial."""
from evaluate_staged import Base,ROOT,video,np,sys
from staged_sac import w,params
e=int(sys.argv[1])
data=np.load(ROOT/f'scene-{e}.npz')
w.trial(params(e))
cam=Base.__new__(Base)
cam.view=w.mj.MjData(w.m)
cam.r=w.mj.Renderer(w.m,480,640)
video(cam,e,[data[k] for k in ('base','v1','v2')])
del cam.r
