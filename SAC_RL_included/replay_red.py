"""Replay Group 11 episode 0. No policy, network, or robot connection."""
from pathlib import Path
import csv, json
import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from simulate import scene, mj, HERE

# 1. Load just the first episode, ordered by frame. Episode 0 starts at video frame 0.
root = Path.home()/'.cache/huggingface/lerobot/HenryZhang/Group11_data_1763075740.884942'
info = json.loads((root/'meta/info.json').read_text())
fps = info['fps']
rows = pq.read_table(root/'data', filters=[('episode_index','=',0)]).sort_by('frame_index')
states = np.array(rows['observation.state'].to_pylist())
actions = np.array(rows['action'].to_pylist())
names = info['features']['action']['names']
task = pq.read_table(root/'meta/tasks.parquet').to_pandas().index[0]
assert 'red cube' in task and set(rows['task_index'].to_pylist()) == {0}
assert rows['index'].to_pylist() == list(range(len(rows)))
assert np.allclose(rows['timestamp'].to_numpy(), np.arange(len(rows))/fps)
assert np.isfinite([states,actions]).all()
print(task, len(rows), 'frames at', fps, 'Hz')
print('Initial reading:', states[0])
print('First command:', actions[0])

# 2. Keep the existing scene and the same approximate motor mapping as simulate.py.
m = scene()
d = mj.MjData(m)
assert [m.joint(i).name+'.pos' for i in range(6)] == names
lo, hi = m.jnt_range[:6].T.copy()
lo[5] = 0
lower = np.array([-100.]*5 + [0.])
scale = (hi-lo)/(100-lower)
def target(command):
    return lo + (np.clip(command, lower, 100)-lower)*scale

# 3. Set the actual pose only once. From here on the motors move the arm.
d.qpos[:6] = d.ctrl[:] = target(states[0])
mj.mj_forward(m,d)
ticks = round(1/(fps*m.opt.timestep))
assert np.isclose(ticks*m.opt.timestep, 1/fps)
start = d.qpos[6:9].copy()
renderer = mj.Renderer(m,480,640)
def camera(name):
    renderer.update_scene(d,camera=name)
    return renderer.render().copy()

# 4. Build a synchronized movie. The original video is only for comparison.
out = HERE/'red-episode-0'
out.mkdir(exist_ok=True)
font = ImageFont.truetype('DejaVuSans.ttf',22)
video = root/'videos/observation.images.front/chunk-000/file-000.mp4'
actual = []
positions = [start]
with av.open(str(video)) as source, av.open(str(out/'comparison.mp4'),'w') as movie, (out/'trace.csv').open('w') as f:
    frames = source.decode(video=0)
    stream = movie.add_stream('libx264',rate=fps)
    stream.width,stream.height,stream.pix_fmt = 1920,536,'yuv420p'
    stream.options = {'preset':'veryfast','crf':'18'}
    log = csv.writer(f)
    log.writerow(['frame','seconds']+[p+n for p in ('recorded_','command_','sim_') for n in names]+['cube_x','cube_y','cube_z'])

    # 5. Compare the pre-command state, then execute one recorded action.
    for i, command in enumerate(actions):
        measured = lower + (d.qpos[:6]-lo)/scale
        actual.append(measured)
        log.writerow([i,d.time,*states[i],*command,*measured,*d.qpos[6:9]])
        real = next(frames).to_ndarray(format='rgb24')
        pixels = np.hstack([real,camera('front'),camera('side')])
        panel = Image.new('RGB',(1920,536),'#112234')
        panel.paste(Image.fromarray(pixels),(0,56))
        draw = ImageDraw.Draw(panel)
        for j,label in enumerate(['Recorded wrist   /   Episode 0','Simulated wrist',f'MuJoCo   /   Frame {i}    {d.time:.2f} s']):
            draw.text((640*j+18,13),label,font=font,fill='white')
        if i in (190,230,275):
            panel.resize((1200,335)).save(out/f'frame-{i}.jpg',quality=93)
        for packet in stream.encode(av.VideoFrame.from_image(panel)):
            movie.mux(packet)

        # This is the entire control loop. No policy prediction or pose overwrites.
        d.ctrl[:] = target(command)
        mj.mj_step(m,d,nstep=ticks)
        mj.mj_forward(m,d)
        positions.append(d.qpos[6:9].copy())
    for packet in stream.encode():
        movie.mux(packet)

# 6. Measure joint tracking and the cube outcome independently.
print('Mean absolute error in LeRobot units:')
for name,err in zip(names,np.abs(np.array(actual)-states).mean(axis=0)):
    print(name,round(err,2))
x,y,z = positions[-1]
print('Peak rise (mm):',round(1000*(np.max(np.array(positions)[:,2])-start[2]),3))
print('Final cube XYZ (m):',positions[-1])
print('Center inside bin:',abs(x-.2)<.057 and abs(y-.13)<.057 and -.045<z<0)
