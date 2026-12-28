"""Matched-budget residual SAC experiment with ordered, one-time milestones."""
import csv,sys,time
import numpy as np
import torch
from residual_lab import Base,SAC,N,LIMIT,TRAIN,TEST,ROOT as CACHE,params,geometry,w
ROOT=CACHE.parent/'residual_v2'
ROOT.mkdir(exist_ok=True)
EVENTS=['reach','pinch','lift','over_bin','release']

class Stages:
    """Update at 30 Hz. A stage can pay its bonus only once per rollout."""
    def __init__(self):
        self.times=[-1]*5
        self.contact=self.air=self.clear=0
        self.best_height=self.best_transport=0.
        self.lost=False

    def step(self,i,err,gap,offset,rise,grasp,free):
        self.contact=self.contact+1 if grasp else 0
        self.air=self.air+1 if grasp and rise>=20 else 0
        self.clear=self.clear+1 if free else 0
        t=self.times
        r=0.
        # Before a stable pinch, approach the cube and align the pads.
        if t[1]<0:
            r+=(.65*np.exp(-err/.04)+.25*float(grasp))/5
            if t[0]<0 and err<=.025:
                t[0]=i
                r+=1
            if t[0]>=0 and self.contact>=3:
                t[1]=i
                r+=2
        if t[1]>=0 and grasp:
            # No repeated credit for holding still or cycling up and down.
            h=min(1.,max(0.,rise/60))
            r+=4*max(0.,h-self.best_height)
            self.best_height=max(h,self.best_height)
            if t[2]<0 and self.air>=6:
                t[2]=i
                r+=5
            if t[2]>=0 and rise>=20:
                progress=np.exp(-np.linalg.norm(offset)/.10)
                r+=10*max(0.,progress-self.best_transport)
                self.best_transport=max(progress,self.best_transport)
                if t[3]<0 and rise>=48 and np.max(abs(offset))<.040:
                    t[3]=i
                    r+=6
        if t[2]>=0 and self.clear>=3:
            if t[3]>=0 and t[4]<0 and np.max(abs(offset))<.040 and gap>.032:
                t[4]=i
                r+=6
            elif not self.lost and t[4]<0 and np.max(abs(offset))>=.040:
                self.lost=True
                r-=3
        return r

def episode(e,agent,base=None,learn=False,seed=42,record=None):
    if base:base.reset(seed)
    else:cached=np.load(CACHE/f'base-{e}.npy')
    prev=np.zeros(6)
    u=np.zeros(6)
    x=None
    reward=total=0.
    touching=False
    lifted=False
    stages=Stages()
    minimum=1000.
    def save(y,done):
        if learn:
            agent.store(x,u,reward,y,done)
            agent.update()
    def control(i,state):
        nonlocal x,u,prev,reward,total
        action=base(i,state) if base else cached[i]
        if i%5==0:
            dist,gap,c,to_bin=geometry()
            y=np.clip(np.r_[state/100,action/100,w.d.qvel[:6]/5,dist/.05,gap/.05,
                            to_bin/.2,w.d.qvel[6:9],u,float(touching),float(lifted)],-4,4)
            if x is not None:save(y,False)
            x=y
            prev=u
            u=agent.act(x,learn) if agent else np.zeros(6)
            reward=0.
        delta=prev+(u-prev)*((i%5+1)/5)
        return action+LIMIT*delta
    length=int((w.ep==e).sum())
    def after(i,rise,grasp):
        nonlocal reward,total,touching,lifted,minimum
        if record is not None:record.append(w.d.qpos.copy())
        if i>=length:return
        touching=grasp
        lifted=lifted or (grasp and rise>=20)
        dist,gap,c,to_bin=geometry()
        err=np.linalg.norm(dist)
        minimum=min(minimum,err*1000)
        free=not grasp
        if stages.times[2]>=0 and free:
            for contact in w.d.contact:
                pair=(contact.geom1,contact.geom2)
                if w.cube in pair and any(w.m.geom_bodyid[g] in (w.fixed,w.moving) for g in pair):
                    free=False
                    break
        score=stages.step(i,err,gap,to_bin[:2],rise,grasp,free)
        score-=(.04*np.mean(u*u)+.04*np.mean((u-prev)**2))/5
        reward+=score
        total+=score
    result=w.trial(params(e),after,control)
    reward+=30*result[11]
    save(np.zeros(N),True)
    return [e,round(total+30*result[11],3),round(minimum,2),*result[8:12],*stages.times]
HEADER=['scene','return','min_distance_mm','peak_mm','both_frames','held_frames','placed']+EVENTS
def train(online=False):
    torch.manual_seed(7)
    np.random.seed(7)
    agent=SAC()
    stage='online' if online else 'warm'
    base=None
    if online:
        base=Base()
        state=torch.load(ROOT/'warm.pt',map_location='cpu',weights_only=False)
        agent.__dict__.update(state)
    order=np.concatenate([np.random.permutation(TRAIN) for _ in range(2 if online else 14)])
    start=time.time()
    with (ROOT/(stage+'.csv')).open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['episode','updates']+HEADER)
        for j,e in enumerate(order,1):
            row=episode(e,agent,base,True)
            writer.writerow([j,agent.updates,*row])
            f.flush()
            if j%12==0:
                print(stage,j,agent.updates,*row,round(time.time()-start,1),flush=True)
                torch.save(agent.pi.state_dict(),ROOT/f'{stage}-{j}.pt')
                torch.save(vars(agent),ROOT/(stage+'.tmp'))
                (ROOT/(stage+'.tmp')).replace(ROOT/(stage+'.pt'))
    if base:del base.r
if __name__=='__main__':
    if '--both' in sys.argv:train(False)
    train('--gpu' in sys.argv)
