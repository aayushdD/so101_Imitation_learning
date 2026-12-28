from pathlib import Path
import os, sys, csv, json
from PIL import Image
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
    actions=post(policy.predict_action_chunk(batch))
    assert actions.shape==(1,50,6) and torch.isfinite(actions).all()
out=Path(__file__).resolve().parent/'prediction'
out.mkdir(exist_ok=True)
Image.fromarray(rgb).save(out/'input.png')
names=json.loads((root/'meta/info.json').read_text())['features']['action']['names']
print(f"{'Joint':22} {'State':>10} {'Predicted':>10} {'Recorded':>10}")
for name,state,pred,actual in zip(names,row['observation.state'],actions[0,0],row['action']):
    print(f"{name:22} {state:10.2f} {pred:10.2f} {actual:10.2f}")
with (out/'actions.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(names)
    writer.writerows(actions[0].tolist())
print('Saved input.png and actions.csv in',out)
