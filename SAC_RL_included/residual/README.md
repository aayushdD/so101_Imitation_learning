# Training a correction policy for the SO-101

## Run the experiment

Use the existing Ubuntu Conda environment and the local LeRobot package. Run these commands in the project directory. No physical robot or network is used.

```bash
conda activate lerobot
cd ~/Documents/ChatGPT/robotics
python evaluate_residual.py
xdg-open residual/scene-21.mp4
```

The evaluation program loads the small actor weights from online-24.pt and the original jessi_clipped directory separately. It runs two complete rollouts per scene and writes evaluation.csv and compressed pose histories. The left panel is the base policy. The right panel is the hybrid. It renders scenes 21 and 0 by default. Pass --all-videos to see all six. The last second holds the last motor targets to allow settling. It does not query the policy during that second.

To recreate training from scratch, first save a copy of the residual directory if you want to keep these results. The following commands replace same-named outputs.

```bash
python -u residual_lab.py cache --gpu
python -u residual_lab.py train
python -u residual_lab.py train --gpu
python -u evaluate_residual.py
```

Here --gpu enables the live visual policy and EGL rendering. The small SAC networks run on CPU. The first training command runs the cached curriculum and the second continues its optimizer, replay and target networks with new closed-loop data. Only load full training snapshots warm.pt and online.pt from a trusted local run. They use Python object serialization. Deployment in the simulator only needs the actor state dictionary online-24.pt, the code, the original local checkpoint and simulation assets. Never send these commands to hardware.

## From a physical demonstration to a training scene

The dataset is the local HenryZhang Group11 LeRobot recording. workspace_sweep.py loads each episode's first measured pose. The CSV calibration-audit/pinches.csv supplies an estimated horizontal pinch location from recorded forward kinematics. This gives each episode a different initial cube position. Subtract 6 mm along X and 5 mm along Y, use the arm_only joint mapping, put the table at −29 mm and place a 30 mm cube on it. The cube center begins at −14 mm. The bin center is at (200,130) mm. Contact settings are the Phase 2 firm configuration. These are estimated properties. The simulation does not know the original physical camera extrinsics or actual object coordinates.

Only initial conditions and the episode duration are taken from the demonstration in the controller runs. No expert action is used as a learning target. The task text is fixed to picking up the red cube and placing it in the bin. The initial placements are reconstructed with hindsight, which would be unavailable on a physical robot. Scene numbers 0–11 are training conditions, 21, 25, 27 and 29 are separate conditions for this SAC experiment. They have been used previously to study the simulator and may be in the original imitation model's training data. This is a small internal test of residual control, not an independent benchmark of the vision model.

## Follow one step in residual_lab.py

1. Base loads the checkpoint, its preprocessor and postprocessor. Frozen weights and inference mode keep gradients out of SmolVLA. The clean wrist RGB image is 480 by 640. Its channels move to the front and bytes become floats in [0,1]. The current simulated angles are converted back to LeRobot units before preprocessing.
2. SmolVLA predicts 50 six-joint targets every 50 frames. A frame lasts 1/30 simulated second, so visual replanning takes place about every 1.67 seconds. Each target is still sent on its own frame. The residual actor gets a new state every five frames, or 6 Hz. The 600 Hz physics engine takes 20 integration ticks per frame.
3. In each controller call, the hybrid adds a small six-vector to the current base action. Joint order is pan, shoulder lift, elbow, wrist flex, wrist roll, gripper. The per-joint limits in LeRobot units are [13,12,12,12,7,16]. At a new SAC decision the policy produces a vector u in [−1,1]. Over five frames, linearly interpolate from the previous u to the new u with fractions 0.2, 0.4, 0.6, 0.8, 1. Multiply by the limits and add to the base. A pan correction of 0.5 therefore adds 6.5 units once fully applied. Zero correction recovers the base controller.
4. workspace_sweep.trial clips the sum in LeRobot units, converts to radians using the gain and bias, then clips to joint limits. The command is a servo target. Actual motion is determined by actuator torques, damping, gravity and contact. No state is teleported after initialization.
5. The after callback measures geometry, reward and grasp status. A transition is stored after five frames with their accumulated reward, the next observation and a terminal flag. At episode end the final placement bonus uses the outcome after settling. The final transition does not bootstrap.

## The actor's 36 numbers

| Python slice | Quantity | Scaling |
|---|---|---|
| 0:6 | Current joint readings | divide by 100 |
| 6:12 | Current SmolVLA target | divide by 100 |
| 12:18 | Six joint velocities in rad/s | divide by 5 |
| 18:21 | Cube minus pinch midpoint in meters | divide by 0.05 |
| 21 | Finger sample separation in meters | divide by 0.05 |
| 22:25 | Bin goal minus cube in meters | divide by 0.2 |
| 25:28 | Cube linear velocity in m/s | unchanged |
| 28:34 | Previous normalized residual target | unchanged |
| 34 | Both finger bodies touching cube | 0 or 1 |
| 35 | Ever reached 20 mm rise with both bodies touching | 0 or 1 |

Inputs are clipped to [−4,4]. The last two flags describe different events. Even brief contact above the height threshold sets the reward flag. Evaluation requires six consecutive frames. The pinch point averages two approximate pad samples transformed from the finger bodies into the world. The residual uses privileged geometric information. An actual arm would need sensing or estimation of these features. The policy does not receive the future plan, episode ID, or demonstration actions. Hidden plan phase makes the observation only a partial description of the full control state.

## Reward in detail

Use meters for geometry and millimeters for rise. Let D be the Euclidean distance from the pad midpoint to the cube center, G the sampled gap, B the horizontal cube-to-bin distance and H the rise in millimeters. Define A = exp(−D/0.04), W = exp(−|G−0.03|/0.012), T = exp(−B/0.10). C denotes current two-body contact, L the one-frame lift history flag, u the new normalized correction and v its predecessor.

Each 30 Hz frame contributes one fifth of the following expression, so five frames produce roughly one decision's average score.

```
0.60 A + 0.25 A W
+ C
+ C clip(H / 60, 0, 1) (2 + 3 T)
+ L T
- 0.04 mean(u²) - 0.04 mean((u-v)²)
```

At the end add 15 if the placement test passes. The CSV return is the undiscounted sum. The learner discounts future decision rewards by 0.98 per decision. A reward at 30 decisions (five seconds) carries about 55% of its original weight. A placement bonus may therefore provide little signal early in a long trajectory.

The proximity terms give feedback before the first contact. The gap term favors plausible finger spacing. The contact term rewards a pinch, even when the cube stays on the table. The lift term pays more for transporting the cube while holding it. The history term rewards keeping it near the bin after lifting. The penalties discourage large and abrupt corrections. These are engineering choices, not measured properties of the real task. The shaping can reward lingering in contact, holding rather than releasing, and even accidental brief lifts. This is why return is reported separately from completion.

## What actually learns

Soft Actor-Critic learns one stochastic actor and two independent critics. Each network has two 96-unit ReLU hidden layers. The actor maps 36 features to six means and six log standard deviations, clipped for the log standard deviations to [−4,0]. A normally distributed noise vector gives u = tanh(mean + std × noise). During evaluation only tanh(mean) is used. The log probability includes the correction for tanh squashing. The initial mean is near zero and the initial log standard deviation is −1.25. The frozen model receives no optimizer updates.

Each critic receives 42 inputs (36 features and six normalized actions) and predicts one discounted soft return. The replay buffer stores 50,000 transitions. After 384 transitions the agent draws random batches of 128 with replacement and performs one update per decision. In this run the buffer does not wrap. The target uses a fresh actor sample at the next observation and the lower of two slowly updated target critics.

```
target = r + 0.98 (1 - done) [min(Q1_target, Q2_target) - 0.035 log pi(u_next | x_next)]
critic loss = average squared error from target over both critics
actor loss  = average [0.035 log pi(u | x) - min(Q1(x,u), Q2(x,u))]
target weights = 0.99 old target weights + 0.01 current critic weights
```

The minimum limits optimistic value estimates. Entropy encourages exploration. The coefficient 0.035 is fixed. Both Adam optimizers use learning rate 0.0003, with gradient norms capped at 10. Critic parameters are frozen during the actor update while gradients flow through their action inputs. The target critics have no gradient updates. All these operations are in SAC.update. Each 380-command episode normally yields 76 transitions. The training CSV records the actual update counts.

## Why two stages?

The cached stage saves one sequence of base commands per scene, generated by the frozen model as it controlled the simulated arm without assistance. It reuses these actions during 14 shuffled passes through 12 scenes. Every residual action still changes real MuJoCo dynamics. Once the hybrid deviates from the unassisted path, future cached commands correspond to images the current robot may never see. This approximation reduces inference cost but can teach corrections that do not transfer.

The online stage makes two further shuffled passes through the scenes. At each 50-frame boundary the frozen model now sees the current hybrid state and a newly rendered image, and produces the next plan. The replay buffer retains older transitions, so random batches are still dominated by cached experience. The final evaluation always runs live inference on both sides. Seed 42 resets the base sampler for each scene. CPU exploration and scene ordering start from seed 7 per stage. CUDA and contact dynamics may cause small differences between runs.

## Interpreting the experiment

A pickup requires two contacting finger bodies and at least 20 mm rise for six consecutive sampled frames (0.2 seconds). Peak height alone can reflect a knock. The placement metric additionally checks that the rotated cube footprint fits inside the bin walls, the cube rests at floor level after settling, translational speed is below 0.01 m/s and the fingers are clear. The contact check is sampled at control frequency. The CSV minimum distance measures the closest sampled finger midpoint, not collision distance. The NPZ files contain arrays of post-step generalized positions including the 30 settling frames. A controlled comparison changes only the residual network between paired trials.

A stronger follow-up would collect substantially more on-policy-scene experience using fresh visual predictions, increase sampling of recent transitions, introduce successful starts near transport and release, and reward milestones once. Reserve unseen initial placements, vary inference seeds and separately count grasp, lift, carry, release and placement before choosing a checkpoint. Do not use evaluation outcomes to tune and then report the same scenes as fresh validation.
