"""Fast reward regression tests plus MuJoCo handoff verification."""
import numpy as np
from curriculum import Progress,verify

def test_reward():
    p=Progress()
    far=np.array([.15,0])
    near=np.array([.02,0])
    def step(i,distance=.04,height=0,held=False,offset=far):
        return p.step(i,distance,.036,offset,height,held,not held)
    assert np.isclose(step(0),3/np.e)
    assert all(abs(step(i))<1e-12 for i in range(1,100))
    assert abs(step(100,.06))<1e-12 and abs(step(101))<1e-12
    assert np.isclose(step(102,.01),1+3*(np.exp(-.25)-np.exp(-1)))
    for i in range(103,105):assert abs(step(i,.01,0,True))<1e-12
    assert np.isclose(step(105,.01,0,True),2)
    for i in range(106,112):step(i,.01,50,True)
    assert step(112,.01,50,True)==0
    assert step(113,.01,50,True,near)>6
    for i in range(114,116):assert step(i,.01,50,False,near)==0
    assert step(116,.01,50,False,near)==6
    assert step(117,.01,50,False,near)==0
    assert p.times==[102,105,111,113,116]
    assert p.features()[:5]==[1.]*5 and len(p.features())==8

if __name__=='__main__':
    test_reward()
    print('Reward checks passed')
    verify()
