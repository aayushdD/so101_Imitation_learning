from pathlib import Path
import os, sys, time
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,str(Path(__file__).resolve().parent/'.runtime'))
import torch, av, pyarrow.parquet as pq
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

root=Path.home()/'.cache/huggingface/lerobot/HenryZhang/Group11_data_1763075740.884942'
model=Path.home()/'project_files/jessi_clipped'
row=pq.read_table(root/'data').slice(0,1).to_pylist()[0]
task=pq.read_table(root/'meta/tasks.parquet').to_pandas().index[row['task_index']]
with av.open(str(next(root.glob('videos/observation.images.front/*/*.mp4')))) as v:
    rgb=next(v.decode(video=0)).to_ndarray(format='rgb24')
obs={'observation.images.front':torch.from_numpy(rgb).permute(2,0,1).float()/255,
     'observation.state':torch.tensor(row['observation.state'],dtype=torch.float32),'task':task}
torch.manual_seed(42)
print(torch.cuda.get_device_name(),task)
policy=SmolVLAPolicy.from_pretrained(str(model)).to('cuda').eval().requires_grad_(False)
pre,post=make_pre_post_processors(policy.config,pretrained_path=str(model))
with torch.inference_mode():
    batch=pre(obs)
    for i in range(3):
        policy.reset()
        torch.cuda.synchronize()
        start=time.perf_counter()
        chunk=policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        actions=post(chunk)
        assert chunk.is_cuda and actions.shape==(1,50,6) and torch.isfinite(actions).all()
        print(chunk.device,actions.shape,round(elapsed,3),'s',actions[0,0].tolist())
    print('Peak allocated MiB',torch.cuda.max_memory_allocated()/2**20)
