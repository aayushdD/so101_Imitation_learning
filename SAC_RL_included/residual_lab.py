"""Train or evaluate residual SAC on top of frozen jessi_clipped."""
import os,sys,time,csv,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
if '--gpu' in sys.argv: os.environ['MUJOCO_GL']='egl'
import workspace_sweep as w
from simulate import HERE,TASK,mj
torch.set_num_threads(1)
ROOT=HERE/'residual'
w.firm()
gain,bias=w.gains['arm_only']
TRAIN=list(range(12))
TEST=[21,25,27,29]
def params(e):return ('arm_only',-29,30,-6,-5,e)

class Base:
    def __init__(self):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        path=str(Path.home()/'project_files/jessi_clipped')
        self.policy=SmolVLAPolicy.from_pretrained(path).to('cuda').eval().requires_grad_(False)
        self.pre,self.post=make_pre_post_processors(self.policy.config,pretrained_path=path)
        self.view=mj.MjData(w.m)
        self.r=mj.Renderer(w.m,480,640)
    def render(self,q,cam='front'):
        self.view.qpos[:]=q
        mj.mj_forward(w.m,self.view)
        self.r.update_scene(self.view,camera=cam)
        return self.r.render().copy()
    def reset(self,seed):
        self.policy.reset()
        torch.cuda.manual_seed(seed)
        self.gen=torch.Generator().manual_seed(seed).get_state()
    @torch.inference_mode()
    def __call__(self,i,state):
        if i%50==0:
            obs={'observation.images.front':torch.from_numpy(self.render(w.d.qpos)).permute(2,0,1).float()/255,
                 'observation.state':torch.tensor(state,dtype=torch.float32),'task':TASK}
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.gen)
                self.plan=self.post(self.policy.predict_action_chunk(self.pre(obs)))[0].cpu().numpy()
                self.gen=torch.get_rng_state()
            assert self.plan.shape==(50,6) and np.isfinite(self.plan).all()
        return self.plan[i%50]

def cache():
    base=Base()
    for e in TRAIN:
        base.reset(42)
        actions=[]
        def control(i,state):
            actions.append(base(i,state).copy())
            return actions[-1]
        start=time.time()
        result=w.trial(params(e),controller=control)
        np.save(ROOT/f'base-{e}.npy',actions)
        print(e,*result[8:12],round(time.time()-start,2),'seconds',flush=True)
    del base.r
if __name__=='__main__' and 'cache' in sys.argv:cache()

# One SAC action every 5 frames. Interpolate command offsets over those frames.
LIMIT=np.array([13.,12.,12.,12.,7.,16.])
N=36
def mlp(n,out):
    return nn.Sequential(nn.Linear(n,96),nn.ReLU(),nn.Linear(96,96),nn.ReLU(),nn.Linear(96,out))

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
        if self.count<384:return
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

pads=[('gripper_link',[-.0079,-.00015,-.100]),('moving_jaw_so101_v1_link',[-.0123,-.0766,.0189])]
def geometry():
    d=w.d
    mj.mj_kinematics(w.m,d)
    p,q=[d.body(n).xpos+d.body(n).xmat.reshape(3,3)@v for n,v in pads]
    c=d.qpos[6:9]
    return c-(p+q)/2,np.linalg.norm(p-q),c,np.array([.2,.13,-.014])-c

def episode(e,agent,base=None,learn=False,seed=42,record=None):
    if base:base.reset(seed)
    else:cached=np.load(ROOT/f'base-{e}.npy')
    prev=np.zeros(6)
    u=np.zeros(6)
    x=None
    reward=total=0.
    touching=False
    lifted=False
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
        near=np.exp(-err/.04)
        transport=np.exp(-np.linalg.norm(to_bin[:2])/.10)
        score=(.6*near+.25*near*np.exp(-abs(gap-.03)/.012)
               +1.*grasp+float(grasp)*np.clip(rise/60,0,1)*(2+3*transport)
               +float(lifted)*transport-.04*np.mean(u*u)-.04*np.mean((u-prev)**2))/5
        reward+=score
        total+=score
    result=w.trial(params(e),after,control)
    reward+=15*result[11]
    save(np.zeros(N),True)
    return [e,round(total+15*result[11],3),round(minimum,2),*result[8:12]]
HEADER=['scene','return','min_distance_mm','peak_mm','both_frames','held_frames','placed']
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
if __name__=='__main__' and 'train' in sys.argv:train('--gpu' in sys.argv)
