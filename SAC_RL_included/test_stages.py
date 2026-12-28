"""Check milestones and exercise actual recorded actions as a positive control."""
from staged_sac import Stages,w,params,np
from residual_lab import pads,mj
view=mj.MjData(w.m)
def geometry():
    view.qpos[:]=w.d.qpos
    mj.mj_kinematics(w.m,view)
    p,q=[view.body(n).xpos+view.body(n).xmat.reshape(3,3)@v for n,v in pads]
    c=view.qpos[6:9]
    return c-(p+q)/2,np.linalg.norm(p-q),c,np.array([.2,.13,-.014])-c

def verify():
    stage=Stages()
    near=np.array([.01,0])
    far=np.array([.15,0])
    def step(i,h,contact,offset=far):
        return stage.step(i,.01,.036,offset,h,contact,not contact)
    assert step(0,0,False)>1
    step(1,0,True)
    step(2,0,True)
    assert np.isclose(step(3,0,True),2+(.65*np.exp(-.25)+.25)/5)
    assert step(4,0,True)==0
    for i in range(5,10):step(i,50,True)
    assert stage.times[2]==-1
    assert step(10,50,True)>5
    assert step(11,50,True)==0
    assert step(12,50,True,near)>6
    assert step(13,50,True,near)==0
    for i in (14,15):assert step(i,48,False,near)==0
    assert step(16,48,False,near)==6
    assert step(17,48,False,near)==0
    assert stage.times==[0,3,10,12,16]
    stage=Stages()
    for i in range(6):step(i,50,True)
    for i in (6,7):step(i,40,False)
    assert step(8,30,False)==-3 and step(9,30,False)==0
    assert stage.times[3:]==[-1,-1]
    print('One-time rewards, threshold durations and drop penalty passed.')
    for e in [0,1]:
        stage=Stages()
        def after(i,rise,grasp):
            dist,gap,c,to_bin=geometry()
            free=not any(w.cube in (c.geom1,c.geom2) and any(w.m.geom_bodyid[g] in (w.fixed,w.moving) for g in (c.geom1,c.geom2)) for c in w.d.contact)
            stage.step(i,np.linalg.norm(dist),gap,to_bin[:2],rise,grasp,free)
        result=w.trial(params(e),after)
        print('Recorded commands',e,stage.times,'placed',result[11])
        assert result[11]==1
if __name__=='__main__':verify()
