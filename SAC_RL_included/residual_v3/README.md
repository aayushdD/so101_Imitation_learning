# V3 · learning from progressively earlier handoffs

## Run on the existing Ubuntu workspace

```bash
conda activate lerobot
cd ~/Documents/ChatGPT/robotics
python test_curriculum.py
python -u evaluate_v3.py
python report_v3.py
xdg-open residual_v3/scene-0.mp4
```

The evaluation command runs from saved checkpoints and needs the GPU. It replaces evaluation files. Add --all to render all six scenes. To train from scratch, first preserve the current residual_v3 folder if you want both sets of weights, then run the next command before evaluation.

```bash
python -u curriculum.py --gpu
```

The script depends on the original project files, workspace_sweep.py, the phase 1/2 calibration data, the 12 base action sequences in residual/, the local LeRobot runtime and jessi_clipped. It uses no physical robot. Running curriculum.py without --gpu only verifies replay prefixes. actor-196.pt is the final 44-input residual network, not a standalone SmolVLA checkpoint. training.pt stores the full optimizer, critics, target networks and replay buffer. Only load full Python training snapshots from trusted sources.

## 1. Remove the reward for waiting

V2 could accumulate points by hovering close to the cube. V3 computes p = exp(−distance / 0.04), using meters. It awards 3 times the positive improvement over the best p in this episode, until stable pinch. The best starts at zero, so the first observation counts. At 40 mm this pays 1.104. Remaining there or backing away and returning pays zero. At 20 mm the next improvement pays about 0.716, plus the one-time reach point. Total approach progress is bounded by three. The continuous early contact reward is removed too. In Progress.step the inherited V2 step is called first, then its dense approach and contact term is subtracted before adding bounded progress. This keeps all other milestones identical.

The V2 milestones still award reach within 25 mm (+1), three consecutive frames of pinch (+2), best height progress up to 60 mm (+4 total), six consecutive frames at least 20 mm above initial height with two-finger contact (+5), and best horizontal transport progress (+10 total). The over-bin event requires 48 mm rise with both horizontal errors below 40 mm (+6). Release requires the over-bin event, three frames clear of both fingers, a gap above 32 mm and the cube still in the horizontal window (+6). The first premature loss outside the window costs 3. Correction size and abrupt changes still cost 0.04 times each mean square per decision.

The +30 placement bonus is tested separately after settling, using the original sustained lift, full cube footprint, floor height, speed and no-contact criteria. A successful landing can bypass the narrower intermediate milestones, for example by releasing before the cube center is over the bin. Inspect placed independently of over_bin and release.

## 2. Give the actor progress information

The same first 36 features are described in residual/README.md. V3 appends five achieved flags in chronological order, best proximity, best height and best transport. This makes 44 features and 50 inputs for each critic after appending the six actions. The earlier proposal of 43 did not include best proximity, which matters to the new reward. The actor still cannot see every contact counter, the drop penalty flag or future plans. Features include exact simulated cube position. This is not a physical deployment policy.

## 3. Start with a real grasp in simulation

verify() replays training demonstrations and checks for a successful terminal placement, ordered milestones and a handoff with time to release. It found scenes 0, 1, 6 and 10. A second replay checks that the controller callback reproduces the exact positions and velocities including the moving cube and matching contact at all four boundaries. Forward kinematics for pad estimation uses a separate MuJoCo data object to avoid perturbing physics.

Each assisted run starts at time zero. Recorded actions drive the physics until the handoff. No cube attachment, object teleportation or guessed joint velocities are required. The prefix updates the progress tracker but supplies no SAC transitions or rewards. At handoff, SmolVLA generates a fresh 50-action plan from the current simulated observation, reset to seed 42. The agent then gets 100 motor frames (20 residual decisions) before the last target is held to the end. This short window can be too short to finish some attempts. Final placement still uses the full physical trajectory, including any lift inherited from the demonstration. Assisted outcomes must be kept separate.

## 4. Move the handoff earlier

| Phase | Episodes | Starting point for learned control |
|---|---:|---|
| Release | 16 | One frame after the replay first crosses the over-bin threshold |
| Carry | 16 | One frame after the replay first sustains a lift |
| Lift | 16 | One frame after stable pinch |
| Approach | 16 | 25 frames before stable pinch |
| Cached | 96 | Full start, previously generated unassisted base plans |
| Live | 36 | Full start, fresh visual predictions every 50 frames |

The first 24 full live episodes have independent X/Y cube shifts sampled uniformly within ±4 mm. The final 12 have no shift. The manipulation task remains one red cube. There is no per-scene correction from a demonstration after handoff. Geometric initial conditions still use reconstructed demonstration locations. Full starts use the first measured pose and no demonstrated action prefix.

The training order is fixed by phase and shuffled within each cycle. Each 5-frame transition enters a 50,000-row buffer. Updates start at transition 64 instead of 384 so the first 320-transition lesson can train immediately. After that there is one update per transition. The critics use discount 0.98, entropy weight 0.035, batch size 128, Adam 0.0003 and target interpolation 0.01. This is a multi-change pilot, not a controlled ablation of only the reward. V1 and V2 each had 14,209 updates. V3 has 64 × 20 + 132 × 76 − 63 = 11,249 updates.

## 5. Interpret the files

In train.csv, handoff is the first motor frame controlled by the hybrid. Times in reach through release are zero-based frames, with −1 for never. Values below handoff were earned by the prefix, so report_v3.py excludes them from milestone counts. Peak and held_frames span the whole simulation. Use the full-start rows for autonomous pickup claims. The evaluation uses no residual exploration, the same isolated geometry helper for each controller, and fixed base sampling seeds. The four test scene IDs were excluded from residual optimization but examined earlier in the project. Two familiar scenes provide additional diagnostics. assisted.csv separately compares base and v3 on the easier carry and release resets. The comparison videos show full starts only. A single seed and a small set of scenes cannot establish generalization.

## What happened in this run

The final 36 live full starts had seven sustained lifts and three physical placements, at training episodes 169, 175 and 191. Episode 191 did not trigger the narrower release bonus. Peak rise alone is insufficient. Use held_frames >= 6 for a physical lift. The lift column is the time of the staged bonus, which additionally requires prior milestones.

The final mean-action actor did not lift on the six standard rollouts. retry.csv contains additional evaluations at the three initial positions from successful exploratory attempts. No controller placed on these retries. From the four familiar handoffs of each type, v3 placed 3/4 when taking over above the bin and 3/4 when taking over just after lift. SmolVLA placed 1/4 in each group. These eight assisted cases do not measure getting to the cube.

Use python plot_v3.py to regenerate full-starts.png. Use python show_handoff.py to see a separate run with the policy switch labeled. For an approximate reconstruction, python replay_v3.py reads only the local trusted full training snapshot, takes the saved residual actions from its buffer and recomputes live base actions. This is not inference with the final actor. Episodes 169 and 191 reproduced placement, milestone frames, contact counts and peak rise to 0.05 mm, with some differences in intermediate inputs. Episode 175 diverged and has no reconstruction video. The saved buffer stores decision transitions rather than every video frame. Contact-sensitive rollouts may vary on repeat.
