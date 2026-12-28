# Staged residual SAC experiment

## Reproduce on Ubuntu

Use the existing local LeRobot runtime, cached Group11 scenes and frozen jessi_clipped. No robot connection. The CPU command takes the 12 saved base plans from residual/base-0.npy through base-11.npy. The live command and evaluator require the GPU. Rerunning replaces outputs under residual_v2, so copy that directory first if you want to preserve this particular run.

```bash
conda activate lerobot
cd ~/Documents/ChatGPT/robotics
python test_stages.py
python -u staged_sac.py
python -u staged_sac.py --gpu
python -u evaluate_staged.py
python staged_report.py
xdg-open residual_v2/scene-1.mp4
```

To evaluate the saved results without retraining, skip both staged_sac.py commands. Add --all-videos to evaluate_staged.py to render all six evaluations. Evaluation needs both original and staged online-24.pt actor files. Only use the full warm.pt resume file from a trusted run, because it contains serialized Python objects.

## Read the code in execution order

1. staged_sac.train creates a new SAC instance. This reuses the actor network, twin critics, target networks and update rules in residual_lab.py. It does not load version 1's actor into the version 2 training run. Version 1 was trained with different reward labels, so its replay buffer would be inappropriate here.
2. The first pass runs 14 shuffled cycles through scenes 0–11. Each scene reads an imitation policy action sequence previously generated independently from its unassisted rollout. Corrections change the physics in real time but do not change the cached plan. In the second pass the program restores the complete v2 warm checkpoint, including the replay buffer and optimizer state, then runs two shuffled cycles of 12 scenes with fresh SmolVLA predictions. The visual policy sees the actual hybrid state every 50 frames. Cached data still dominates the replay buffer.
3. episode sets the initial scene, zeros previous corrections and creates one new Stages object. It passes two callbacks into workspace_sweep.trial. The control callback receives the current state before the physics step. The after callback measures the outcome after 20 physics ticks.
4. Every fifth frame the actor receives the same 36 features as v1, including exact simulator cube geometry. The previous transition is stored and one gradient update is attempted. The actor's six normalized outputs are scaled by [13,12,12,12,7,16] and blended over five frames. Every frame the sum with the corresponding base action is clipped and converted to motor targets. Each episode includes a final second holding the last targets for the placement check.
5. The reward tracker runs every active frame. Its times array holds the first frame of each milestone or −1 if absent. These frame numbers are the final five columns of warm.csv, online.csv and evaluation.csv. Divide by 30 for approximate episode time. The state machine tracks reward history outside the actor. The actor still sees v1's contact and ever-lifted flags, not the full stage history, so this is partially observable.
6. Before a stable pinch, each frame earns (0.65 exp(−distance/0.04) + 0.25 contact)/5 with distance in meters. Reaching within 25 mm gives +1. Three consecutive two-finger contacts after reaching give +2. After that pinch, approach shaping stops permanently for this episode. Holding still cannot repeatedly earn pinch bonuses.
7. For a grasp, record the best clipped rise fraction h = clip(rise_mm/60,0,1). Add 4 times each positive increase above the earlier record. Moving from 15 to 30 mm pays +1 if 15 was the previous record. Returning from 10 to 30 mm pays nothing once 30 has already been seen. Six consecutive two-finger frames at 20 mm or higher give +5.
8. After a sustained lift, while contacting and at least 20 mm up, compute exp(−horizontal_distance_to_bin/0.10) in meters. Pay 10 times the positive increase over its best value, initialized at zero. At 48 mm or more of rise and within 40 mm of the bin center on both horizontal axes, add +6 once. This checks the cube center, not full wall clearance.
9. After this over-bin event, add +6 for three contact-free frames with the cube currently in the horizontal window and sampled gap above 32 mm. A first premature loss outside the window after lifting costs 3. The tracker uses the current position and gap on the qualifying frame. A release alone is not a placement.
10. Subtract 0.04 times each of mean squared residual and mean squared residual change, divided by five per frame. Add +30 for a final successful placement using the original independent physics criterion. This requires a sustained lift, complete rotated footprint inside the bin, floor support, low linear velocity and no finger contact after settling. The terminal check runs even if intermediate bonuses were missed.

## Interpretation

The reward gives feedback as the task progresses. It does not initialize training at later stages or supply expert actions. In particular, a large bonus never encountered cannot teach release. Repeated proximity rewards before pinch can outweigh a pinch followed by a failed lift. At the theoretical maximum approach-only rate, 20 decisions near the cube pay almost 13 points, versus 2 points for a stable pinch. A sensible follow-up would bound approach credit by best progress too and test starts just before a lift. That is a separate change from this matched experiment.

Use summary.csv for training with exploration and evaluation.csv for the final actors with exploration disabled. Do not compare old training returns against the new reward scale. The evaluation uses a common v2 score for all policies. Four previously examined scene IDs were excluded from residual optimization. They are not a new benchmark or proof of real-world performance. Both versions use a fixed seed for each base rollout, and one run per scene is insufficient for statistical conclusions. Simulated contacts can be sensitive to small numerical differences.

## Actual reward diagnostic

There were eight live exploration episodes with no stable pinch. Their mean undiscounted return was 16.85. Eleven pinched without lifting and averaged 9.60. Five lifted and averaged 15.83. These groups differ in scene and trajectory difficulty, so this is a warning about incentives rather than a causal test. It is possible to earn more for waiting near the cube than for making a good attempt. The optimization target additionally discounts future rewards.

To reproduce this check, run the following in Python from the project directory.

```python
import pandas as pd
t = pd.read_csv('residual_v2/online.csv')
groups = {'no pinch': t.pinch < 0,
          'pinch only': (t.pinch >= 0) & (t.lift < 0),
          'lift': t.lift >= 0}
for label, mask in groups.items():
    print(label, mask.sum(), t.loc[mask, 'return'].mean())
```

The positive-control script uses a separate MuJoCo data object for measurement. In an initial recorded-action diagnostic, calling mj_kinematics on the live data changed the final outcome of scene 0. The isolated diagnostic reproduced both successful placements. The matched training/evaluation code retains the original shared geometry helper from version 1 in all three controller runs. Treat contact-sensitive single trials cautiously.
