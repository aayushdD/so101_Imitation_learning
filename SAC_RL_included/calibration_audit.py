"""Offline calibration audit. No robot, MuJoCo, policy or file edits to source data."""
import csv, json, sys
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import pyarrow.parquet as pq

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here/'.runtime'))
from lerobot.motors.motors_bus import MotorsBus, MotorNormMode
from lerobot.motors.feetech.tables import MODEL_RESOLUTION

# 1. Use measured states. Actions can come from another controller or leader.
cache = Path.home()/'.cache/huggingface/lerobot'
root = cache/'HenryZhang/Group11_data_1763075740.884942'
info = json.loads((root/'meta/info.json').read_text())
names = [x.removesuffix('.pos') for x in info['features']['observation.state']['names']]
rows = pq.read_table(root/'data',columns=['observation.state','episode_index','frame_index']).sort_by([('episode_index','ascending'),('frame_index','ascending')])
states = np.array(rows['observation.state'].to_pylist())
episodes = np.array(rows['episode_index'])
print(len(states),'states in',len(np.unique(episodes)),'episodes')
joints = ET.parse(here/'arm.xml').findall('.//worldbody//joint')
assert names == [j.get('name') for j in joints] and names[-1]=='gripper'
limits = np.array([np.fromstring(j.get('range'),sep=' ') for j in joints])
limits[-1,0] = 0 # simulate.py's command convention
width = np.degrees(limits[:,1]-limits[:,0])
resolution = MODEL_RESOLUTION['sts3215']
low = np.array([-100.]*5+[0.])
fraction = (states-low)/(100-low)
assert np.all((fraction>=0)&(fraction<=1))

# 2. A measured position must be an integer number of ticks from the calibrated minimum.
# Float32 storage introduces rounding. Allow 0.001 tick, well below half a tick.
def error(span):
    ticks = fraction*span
    return abs(ticks-np.rint(ticks))

files = sorted((cache/'calibration/robots/so101_follower').glob('*.json'))
out = here/'calibration-audit'
out.mkdir(exist_ok=True)
with (out/'local-files.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['file','joint','span_ticks','percent_on_grid','worst_error_ticks'])
    for file in files:
        cal = json.loads(file.read_text())
        span = np.array([cal[n]['range_max']-cal[n]['range_min'] for n in names])
        err = error(span)
        print(file.name, 'fully matching joints:', [n for n,e in zip(names,err.max(0)) if e<.001])
        for j,n in enumerate(names):
            writer.writerow([file.name,n,span[j],100*(err[:,j]<.001).mean(),err[:,j].max()])
        if file.stem=='my_awesome':
            saved = span
            print('Frame 0 ticks above minimum:',(fraction[0]*span).round(4))

# 3. Test all possible single-turn spans against every distinct measurement.
# Restrict memory by eliminating impossible candidates after each block of values.
with (out/'spans.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['joint','saved_ticks','compatible_ticks','max_tick_error','encoder_arc_deg_4096','lerobot_degree_span_4095','sim_command_span_deg'])
    for j,n in enumerate(names):
        candidates = np.arange(1,resolution)
        values = np.unique(fraction[:,j])
        for i in range(0,len(values),128):
            a = values[i:i+128,None]*candidates
            candidates = candidates[(abs(a-a.round())<.001).all(0)]
        print(n,'saved',saved[j],'compatible',candidates,'sim span',round(width[j],2),'deg')
        # 4. Check LeRobot's actual read math with a synthetic register range [0,span].
        # The unknown minimum cancels. No serial port or hardware object is created.
        for span in candidates:
            mode = MotorNormMode.RANGE_0_100 if j==5 else MotorNormMode.RANGE_M100_100
            bus = SimpleNamespace(calibration={n:SimpleNamespace(range_min=0,range_max=int(span),drive_mode=0)},
                apply_drive_mode=False,motors={n:SimpleNamespace(norm_mode=mode)},_id_to_name=lambda _:n)
            ticks = np.rint(values*span).astype(int)
            recovered = [MotorsBus._normalize(bus,{1:int(t)})[1] for t in ticks]
            np.testing.assert_allclose(recovered,low[j]+values*(100-low[j]),rtol=0,atol=1e-5)
            writer.writerow([n,saved[j],span,abs(values*span-ticks).max(),span*360/resolution,span*360/(resolution-1),width[j]])
print('Reports:',out)
