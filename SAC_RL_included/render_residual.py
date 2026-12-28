"""Render an already evaluated trace, no policy or recomputation of actions."""
from evaluate_residual import *
import workspace_sweep as w
from residual_lab import params
import sys
e=int(sys.argv[1])
data=np.load(ROOT/f'scene-{e}.npz')
w.trial(params(e)) # initialize static geometry for the renderer
cam=Base.__new__(Base)
cam.view=w.mj.MjData(w.m)
cam.r=w.mj.Renderer(w.m,480,640)
movie(cam,e,[data['base'],data['hybrid']],ROOT/f'scene-{e}.mp4')
del cam.r
