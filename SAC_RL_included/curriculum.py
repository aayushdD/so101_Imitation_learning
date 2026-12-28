"""v3: physics replay prefixes, bounded progress and observed milestones."""
import csv,sys,os,time
if '--gpu' in sys.argv:os.environ['MUJOCO_GL']='egl'
import numpy as np
import torch
from torch import nn
from residual_lab import Base,mlp,geometry,params,pads,TRAIN,TEST,LIMIT,ROOT as CACHE,w,mj
from staged_sac import Stages,EVENTS
ROOT=CACHE.parent/'residual_v3'
ROOT.mkdir(exist_ok=True)
# Keep an isolated FK workspace. Reading geometry must not change physics.
view=mj.MjData(w.m)
def measure():
    view.qpos[:]=w.d.qpos
    mj.mj_kinematics(w.m,view)
    p,q=[view.body(n).xpos+view.body(n).xmat.reshape(3,3)@v for n,v in pads]
    c=view.qpos[6:9]
    return c-(p+q)/2,np.linalg.norm(p-q),c,np.array([.2,.13,-.014])-c

class Progress(Stages):
    def __init__(self):
        super().__init__()
        self.best_near=0.
    def step(self,i,err,gap,offset,rise,grasp,free):
        # Keep v2 events and lift/transport records, remove ongoing proximity.
        approach=self.times[1]<0
        r=super().step(i,err,gap,offset,rise,grasp,free)
        if approach:
            near=np.exp(-err/.04)
            r-=(.65*near+.25*float(grasp))/5
            r+=3*max(0.,near-self.best_near)
            self.best_near=max(near,self.best_near)
        return r
    def features(self):
        return [float(k>=0) for k in self.times]+[self.best_near,self.best_height,self.best_transport]

def clear():
    for c in w.d.contact:
        pair=(c.geom1,c.geom2)
        if w.cube in pair and any(w.m.geom_bodyid[g] in (w.fixed,w.moving) for g in pair):
            return False
    return True

def observe(stage,i,rise,grasp):
    dist,gap,_,offset=measure()
    return stage.step(i,np.linalg.norm(dist),gap,offset[:2],rise,grasp,clear())

def verify():
    # Search training scenes only for physically successful rollouts.
    starts={}
    for e in TRAIN:
        stage=Progress()
        history=[]
        def after(i,rise,grasp):
            observe(stage,i,rise,grasp)
            history.append((grasp,rise,w.d.qpos.copy(),w.d.qvel.copy()))
        row=w.trial(params(e),after)
        if not row[11] or min(stage.times)<0:continue
        reach,pinch,lift,over,release=stage.times
        if not history[over][0] or release-over<4:continue
        starts[e]=[over+1,lift+1,pinch+1,max(0,pinch-25)]
        # Confirm using actual callback path before switching control.
        def commands(i,state):return w.a[w.ep==e][i]
        def check(i,rise,grasp):
            if i+1 in starts[e]:
                assert np.array_equal(history[i][2],w.d.qpos)
                assert np.array_equal(history[i][3],w.d.qvel)
                assert history[i][0]==grasp
        assert w.trial(params(e),check,commands)[11]
        print('verified',e,stage.times,starts[e],flush=True)
    assert len(starts)>=2
    return starts
N=44
class SAC:
    def __init__(self):
        from copy import deepcopy
        self.pi=mlp(N,12)
        nn.init.uniform_(self.pi[-1].weight,-.003,.003)
        nn.init.zeros_(self.pi[-1].bias)
        self.pi[-1].bias.data[6:]=-1.25
        self.q=nn.ModuleList([mlp(N+6,1) for _ in range(2)])
        self.slow=deepcopy(self.q).requires_grad_(False)
        self.opt_pi=torch.optim.Adam(self.pi.parameters(),lr=.0003)
        self.opt_q=torch.optim.Adam(self.q.parameters(),lr=.0003)
        self.buf=np.zeros((50000,2*N+8),np.float32)
        self.count=0
        self.updates=0
    def sample(self,x):
        mu,logstd=self.pi(x).chunk(2,-1)
        logstd=logstd.clamp(-4,0)
        noise=torch.randn_like(mu)
        u=(mu+noise*logstd.exp()).tanh()
        logp=(-.5*noise.square()-.91893853-logstd-torch.log(1-u.square()+1e-6)).sum(-1,keepdim=True)
        return u,logp
    @torch.no_grad()
    def act(self,x,explore):
        x=torch.as_tensor(x,dtype=torch.float32)
        return (self.sample(x)[0] if explore else self.pi(x)[:6].tanh()).numpy()
    def store(self,x,u,r,y,terminal):
        self.buf[self.count%len(self.buf)]=np.concatenate((x,u,[r,float(terminal)],y))
        self.count+=1
    def update(self):
        if self.count<64:return
        x,u,r,end,y=torch.from_numpy(self.buf[np.random.randint(min(self.count,len(self.buf)),size=128)]).split([N,6,1,1,N],1)
        def value(net,x,u):
            z=torch.cat([x,u],1)
            return torch.cat([q(z) for q in net],1)
        with torch.no_grad():
            v,lp=self.sample(y)
            target=r+.98*(1-end)*(value(self.slow,y,v).amin(1,keepdim=True)-.035*lp)
        loss=(value(self.q,x,u)-target).square().mean()
        self.opt_q.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(),10.)
        self.opt_q.step()
        self.q.requires_grad_(False)
        v,lp=self.sample(x)
        objective=(.035*lp-value(self.q,x,v).amin(1,keepdim=True)).mean()
        self.opt_pi.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(),10.)
        self.opt_pi.step()
        self.q.requires_grad_(True)
        with torch.no_grad():
            for p,t in zip(self.q.parameters(),self.slow.parameters()):t.lerp_(p,.01)
        self.updates+=1
        assert torch.isfinite(loss+objective)


HEADER=['scene','handoff','return','peak_mm','both_frames','held_frames','placed']+EVENTS
def rollout(e,agent,base,start=0,learn=False,record=None,seed=42,version=3,jitter=(0,0)):
    if base: base.reset(seed)
    else:
        assert start==0 and not np.any(jitter)
        cached=np.load(CACHE/f'base-{e}.npy')
    demo=w.a[w.ep==e]
    length=len(demo)
    end=min(length,start+100) if start else length
    stages=Progress()
    x=None
    u=prev=np.zeros(6)
    reward=total=0.
    touching=lifted=False
    last=None
    def learn_one(y,done):
        if learn:
            agent.store(x,u,reward,y,done)
            agent.update()
    def control(i,state):
        nonlocal x,u,prev,reward,last
        if i<start:return demo[i]
        if i>=end:return last
        k=i-start
        action=base(k,state) if base else cached[k]
        if k%5==0:
            dist,gap,_,to_bin=measure()
            y=np.r_[state/100,action/100,w.d.qvel[:6]/5,dist/.05,gap/.05,
                    to_bin/.2,w.d.qvel[6:9],u,float(touching),float(lifted)]
            if version==3:y=np.r_[y,stages.features()]
            y=np.clip(y,-4,4)
            if x is not None:learn_one(y,False)
            x=y
            prev=u
            u=agent.act(x,learn) if agent else np.zeros(6)
            reward=0.
        last=action+LIMIT*(prev+(u-prev)*((k%5+1)/5))
        return last
    def after(i,rise,grasp):
        nonlocal touching,lifted,total,reward
        if record is not None:record.append(w.d.qpos.copy())
        if i>=end:return
        touching=grasp
        lifted=lifted or (grasp and rise>=20)
        score=observe(stages,i,rise,grasp)
        if i<start:return # prefix initializes history only
        score-=(.04*np.mean(u*u)+.04*np.mean((u-prev)**2))/5
        reward+=score
        total+=score
    config=list(params(e))
    config[3]+=jitter[0]
    config[4]+=jitter[1]
    result=w.trial(config,after,control)
    reward+=30*result[11]
    learn_one(np.zeros(N),True)
    return [e,start,round(total+30*result[11],3),*result[8:12],*stages.times]

def train():
    starts=verify()
    base=Base()
    torch.manual_seed(7)
    np.random.seed(7)
    agent=SAC()
    tasks=[]
    for level,name in enumerate(['release','carry','lift','approach']):
        for _ in range(4):
            tasks.extend((name,int(e),starts[e][level]) for e in np.random.permutation(list(starts)))
    for name,passes in [('cached',8),('live',3)]:
        for _ in range(passes):
            tasks.extend((name,int(e),0) for e in np.random.permutation(TRAIN))
    with (ROOT/'train.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['episode','phase','updates','dx_mm','dy_mm']+HEADER)
        for i,(name,e,start) in enumerate(tasks,1):
            jitter=np.random.uniform(-4,4,2) if name=='live' and i<=184 else (0,0)
            row=rollout(e,agent,None if name=='cached' else base,start,True,jitter=jitter)
            writer.writerow([i,name,agent.updates,*jitter,*row])
            f.flush()
            if i%8==0 or i==len(tasks):
                print(i,name,agent.updates,row,flush=True)
                torch.save(agent.pi.state_dict(),ROOT/f'actor-{i}.pt')
        torch.save(vars(agent),ROOT/'training.pt')
    del base.r

if __name__=='__main__':
    if '--gpu' in sys.argv:train()
    else:verify()
