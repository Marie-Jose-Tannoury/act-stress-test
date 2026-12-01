# ACT Research — Experiment Journal

## 23 November 2026 — Project setup

Paper: Zhao et al. (2023)
Learning Fine-Grained Bimanual Manipulation
with Low-Cost Hardware.

Research objective:
Investigate ACT robustness and develop improved
temporal ensembling for unexpected disturbances.

### Experimental configuration

Task: sim_transfer_cube_scripted
Training demonstrations: 50 scripted episodes
Chunk size: k=100
KL weight: beta=10
Models: pretrained seeds 0, 1, 2
Evaluation: 50 episodes per condition
GPU: NVIDIA Tesla P100

### Experiment A — Temporal Ensembling

Slurm job: 1118357

Method             Clean       Cube moved
Original m=0.01     90.7%       36.7%
Newer m=-0.01       85.3%       53.3%
Oracle reset        Not tested  88.7%

Means across three pretrained models.

Paired moved-cube results across 150 episodes:

Newer weighting:
26 recovered, 1 regressed.
Net improvement: +16.7 percentage points.

Oracle reset:
78 recovered, 0 regressed.
Net improvement: +52.0 percentage points.

Finding:
Old action predictions appear to contribute
substantially to failed recovery after disturbances.

Limitation:
The reset method knows the exact teleport time.
It is not yet an automatic change detector.

### Experiment B — Spatial Generalization

Slurm job: 1118358

Training region:
x=[0.00,0.20], y=[0.40,0.60]

OOD left:  18.7% mean success
OOD right: 56.7% mean success

Reference in-distribution: 90.7%.

Finding:
Performance decreases outside the training range,
with a strong asymmetry between left and right.

Limitation:
Physical reachability and failure modes must
be verified before attributing failures to
learned-policy generalization.

### Infrastructure Validation

Project reorganized into:
src/, experiments/, checkpoints/,
outputs/, reference/, incoming/.

Smoke test job: 1118515
Status: COMPLETED (0:0)
Runtime: 3 minutes 19 seconds
All five smoke conditions executed.
All five summary.json files saved.

### Pending Research

1. Implement automatic disturbance detection.
2. Compare adaptive reset with original and oracle TE.
3. Measure false resets on clean episodes.
4. Analyze failure trajectories and OOD reachability.
5. Generate figures for the report and poster.

### Scientific Notes

Results use three model seeds and 50 rollouts
per condition. Report uncertainty and paired
episode outcomes alongside mean success rates.

Teleportation is a controlled stress test,
not a physically realistic disturbance model.

Keep original checkpoints unchanged.

---

## 2026-11-23 — OOD Expert Evaluation and Research Conclusions

### 1. Research context

Paper:
Zhao et al. (2023), Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware.

Algorithm: Action Chunking with Transformers (ACT).

Task: Simulated bimanual cube transfer.

The right arm picks up the cube first and transfers
it to the left arm.

Our project investigates:
1. Robustness to unexpected cube displacement.
2. Spatial out-of-distribution (OOD) generalization.
3. Adaptive temporal ensembling without retraining.

### 2. Experimental configuration

ACT checkpoints: seeds 0, 1, 2.
Training data: 50 scripted demonstrations.
Action chunk size: k=100.
KL weight: beta=10.
Evaluation: 50 episodes per model and condition.
Evaluation pose seed: 1000.

### 3. Temporal ensembling results

Slurm job: 1118357.

                         Clean      Cube moved
Original TE (m=+0.01)    90.7%      36.7%
Newer TE (m=-0.01)       85.3%      53.3%
Oracle ensemble reset    N/A        88.7%

Means across 3 independently trained checkpoints.

Paired comparisons across 150 moved-cube episodes:

Newer weighting:
- 26 recovered episodes
- 1 regressed episode
- Net improvement: +16.7 percentage points

Oracle reset:
- 78 recovered episodes
- 0 regressed episodes
- Net improvement: +52.0 percentage points

Interpretation:
Stale predictions retained by temporal ensembling
appear to contribute substantially to failed
recovery after sudden environmental changes.

Limitation:
The oracle reset uses the simulator's known
teleportation time. It is not deployable as-is.

### 4. Spatial OOD generalization

Slurm job: 1118358.

Original training region:
x in [0.00, 0.20] m
y in [0.40, 0.60] m

OOD left:
x in [-0.05, 0.00] m

OOD right:
x in [0.20, 0.25] m

ACT performance across 3 checkpoints:

In-distribution: 136/150 = 90.7%
OOD left:         28/150 = 18.7%
OOD right:        85/150 = 56.7%

OOD right outperformed OOD left by 38.0
percentage points.

### 5. ACT failure-stage analysis

Maximum reward distributions:

Reward       OOD left      OOD right
0             109             45
1               7             15
2               6              5
3               0              0
4              28             85

Total episodes: 150 per region.

Main observation:
109/150 OOD-left episodes (72.7%) never
achieved a positive task reward.

In OOD-right, this happened in only
45/150 episodes (30.0%).

This indicates that many OOD-left failures occur
before successful task-level pickup progress.

A reward of zero does not necessarily mean that
the gripper never approached the object.

### 6. Initial hypothesis

Because the right arm must grasp the cube first,
we initially hypothesized that OOD-left was more
difficult because those cube positions are farther
from the right robot's base.

This was a plausible geometric explanation, but
it required testing physical feasibility.

### 7. Scripted expert experiment

Evaluation code:
experiments/eval_scripted_expert.py

Slurm script:
experiments/run_expert.sbatch

Full evaluation jobs:
- OOD right: 1118528
- OOD left:  1118529

50 initial cube positions per region.

The original rule-based PickAndTransferPolicy
was evaluated using:
1. End-effector (EE) control.
2. Joint-position trajectory replay.

Results:

                 ACT       Expert EE    Expert joint
OOD left         18.7%     100%         100%
OOD right        56.7%      58%          48%

ACT: 150 evaluations per region across 3 seeds.
Expert: 50 evaluations per region.

OOD LEFT:
The scripted expert succeeded in all 50 episodes
with both control methods.

This demonstrates that the tested OOD-left
positions are feasible for the scripted controller.

Therefore, ACT's low OOD-left performance cannot
be explained simply by physical unreachability.

The results suggest a learned-policy generalization
problem, potentially involving visual localization
or action-trajectory prediction.

OOD RIGHT:
The expert succeeded in 29/50 episodes under
EE control and 24/50 under joint replay.

ACT achieved 85/150 successes across 3 models.

The scripted controller itself is less reliable
in this region, despite its proximity to the
right arm.

Possible explanations include waypoint geometry,
grasp orientation, joint-control limitations,
or other task-specific effects.

Further investigation would be required to
isolate the cause.

### 8. Research conclusions

Finding A:
ACT reproduces strong baseline performance.

Finding B:
Sudden cube displacement strongly reduces
the success rate of the original temporal ensemble.

Finding C:
Favoring newer predictions improves recovery,
but causes a modest reduction in clean performance.

Finding D:
Oracle resetting almost restores baseline success,
suggesting that stale action chunks are an important
part of the recovery problem.

Finding E:
ACT exhibits strongly asymmetric spatial OOD
performance.

Finding F:
The scripted expert succeeds reliably on OOD-left
positions where ACT fails, suggesting a learned-policy
limitation rather than simple workspace unreachability.

Limitations:
- Teleportation is an artificial disturbance.
- The reset currently uses privileged event timing.
- The visual/action cause of OOD failure is not isolated.
- Expert and ACT results use different numbers of trials.
- More physically realistic disturbances remain untested.

### 9. Next research direction

PRIMARY EXTENSION:
Automatic visual disturbance detection and
adaptive temporal-ensemble resetting.

Proposed method:
1. Detect the red cube in overhead camera images.
2. Track its image-space position over time.
3. Identify sudden, unexpected displacement.
4. Reset stale action predictions when triggered.
5. Continue using the pretrained ACT policy.

The detector must not use simulator ground-truth
cube coordinates to trigger resets.

Required evaluation:
- Clean episodes: false reset rate and task success.
- Teleport episodes: detection, recovery and success.
- Three model seeds.
- Paired comparison against original, newer and
  oracle temporal ensembling.

SECONDARY WORK:
- Investigate detection thresholds and occlusion.
- Test different perturbation magnitudes/times.
- Study OOD failure cases if time permits.

### 10. Team coordination

Teammate's extensions:
- Recovery demonstration training.
- Camera dropout.
- Image augmentation.

Our extensions:
- Temporal-ensemble weighting.
- Oracle and automatic ensemble reset.
- Spatial OOD generalization.
- Scripted-expert comparison.

Potential combined experiment:
Evaluate adaptive resetting on the teammate's
recovery-trained checkpoints, if compatible.

### 11. Next immediate action

Implement and independently validate a visual
cube-displacement detector before modifying
ACT's action-selection logic.

No additional model training is currently needed.

## 2026-11-23/24 — Multi-View Visual Detection and Automatic Temporal-Ensemble Reset

### 12. Motivation for the new extension

Our previous experiments showed that ACT struggles to recover when the cube unexpectedly teleports during execution.

Results across three pretrained ACT checkpoints, 50 episodes per checkpoint:

| Method | Clean success | Teleportation success |
|---|---:|---:|
| Original temporal ensembling (m = +0.01) | 90.7% | 36.7% |
| Newer prediction weighting (m = -0.01) | 85.3% | 53.3% |
| Oracle ensemble reset | Not evaluated | 88.7% |

The oracle reset removes all predictions generated before the known teleportation event. It nearly restores clean-task performance, suggesting that stale action predictions are a substantial contributor to recovery failure.

**Research question:** Can we automatically detect environmental changes using camera observations and reset temporal ensembling without knowing when the simulator perturbs the cube?

The proposed method should work without retraining ACT.

### 13. Understanding the camera configuration

Inspection of `src/act/constants.py`, `src/act/sim_env.py`, and `src/act/assets/scene.xml` established the following:

- The pretrained simulated cube-transfer ACT policy uses only the `top` camera.
- The simulator renders three recorded views: `top`, `angle`, and `vis` (`front_close`).
- The `top` and `angle` cameras are stationary relative to the table.
- `front_close` tracks a body associated with the left robot arm, giving it a cinematic appearance.
- Additional left- and right-wrist cameras are defined in robot XML assets, but they are not included among the three recorded views in this evaluator.
- `src/act/visualize_episodes.py` concatenates the three rendered views horizontally, in order: top, angle, vis.

Each view has resolution 640 × 480; combined MP4 videos have resolution 1920 × 480.

**Important:** Our multi-view detector uses the `top` and `angle` views, even though ACT's learned policy receives only `top`. This is an auxiliary perception system, not a modification of ACT's vision encoder.

The physical ALOHA robot has a different camera arrangement. Our simulated multi-view results should not be presented as direct hardware validation.

### 14. First implementation: single-camera detection

Files created:

- `experiments/visual_detector.py`
- `experiments/test_visual_detector.py`
- `experiments/inspect_detector_events.py`

Method:

1. Convert the RGB overhead image to HSV.
2. Segment red pixels using two hue ranges.
3. Find connected components and select the largest sufficiently large red region.
4. Compute the detected cube's image-space centroid.
5. Measure displacement between consecutive valid centroid observations.
6. Trigger an event if displacement exceeds a threshold.

Initial threshold: 12 pixels.

The detector does not require simulator ground-truth cube coordinates.

#### Offline video pilot — Slurm job 1118678

| Video condition | Maximum centroid jump | Events |
|---|---:|---|
| OOD-left, no teleport | 1.47 px | None |
| Cube teleport at timestep 40 | 21.00 px | Frame 41 |

The teleportation was detected successfully.

#### Clean successful-transfer test — Jobs 1118681 and 1118682

Two successful in-distribution ACT episodes were recorded and analyzed.

| Clean episode | Cube detected | Largest jump | False event |
|---|---:|---:|---|
| Clean 0 | 323/400 frames | 16.87 px | Frame 301 |
| Clean 1 | 400/400 frames | 12.90 px | Frame 242 |

The single-camera detector produced false disturbance alerts during ordinary successful manipulation.

Diagnostic figure:

`outputs/figures/detector_events_comparison.png`

These false alerts motivated investigating a second fixed camera rather than simply increasing the displacement threshold.

### 15. Multi-view consensus detector

Proposed method: detect the cube independently in the fixed `top` and `angle` camera views.

For camera c:

D_c(t) = distance between detected cube centroids at t and t-1.

Provisional reset rule:

**Reset if D_top(t) > 12 pixels AND D_angle(t) > 12 pixels.**

Both current and previous detections must be valid in each camera.

The motivation is that occlusion or segmentation errors may affect one view without producing a corresponding change in the other.

Important limitation: agreement between cameras establishes that both views show movement, not necessarily that the movement was unexpected. Normal handling can also produce correlated movement.

#### Offline multi-view test — Job 1118706

| Event | Top jump | Angle jump | Consensus |
|---|---:|---:|---|
| Clean 0, frame 301 | 16.87 px | 0.35 px | No event |
| Clean 1, frame 242 | 12.90 px | 0.20 px | No event |
| Teleport, frame 41 | 21.00 px | 28.40 px | Event detected |

The second camera rejected both single-camera false alerts while preserving the true teleportation event.

Code:

`experiments/test_multiview_detector.py`

CSV results:

`outputs/results/detector_multiview/`

### 16. Live multi-view diagnostic integration

Created a separate evaluator:

`experiments/evaluate_multiview.py`

The original `experiments/evaluate.py` was preserved.

The diagnostic evaluator measures camera displacements during the ACT control loop and writes:

`detector_episodeXXX.csv`

It does not change policy actions, predictions, or temporal ensembling.

#### Live pilot — Job 1118714

Two clean and two teleported episodes were evaluated with ACT checkpoint seed 0.

ACT task success:

- Clean: 2/2.
- Teleported with original TE: 1/2.

Detector results:

- Clean episodes: no two-camera events.
- Teleport episodes: both detected at timestep 41.
- No extra two-camera alerts in these episodes.

Representative live displacement at timestep 41:

- Top: 20.18 pixels.
- Angle: 28.19 pixels.

The live detector correctly identified the perturbation using current simulator observations, without consulting the teleport event time.

### 17. Sixty-episode detector calibration campaign

Configuration:

- Three pretrained ACT checkpoints: seeds 0, 1, 2.
- Ten clean episodes per checkpoint.
- Ten teleported episodes per checkpoint.
- Total: 60 rollout evaluations.
- Pose seed: 2000.
- Teleportation applied after timestep 40.
- Original temporal ensembling, without automatic resets.

Files:

- `experiments/run_multiview_calibration.sbatch`
- `experiments/analyze_multiview_calibration.py`

Results stored in:

`outputs/results/detector_calibration/`

#### Threshold sweep

| Threshold (pixels) | Clean episodes with false alerts | Teleports detected at frame 41 | Moved episodes with extra events |
|---:|---:|---:|---:|
| 6 | 0/30 | 30/30 | 0/30 |
| 8 | 0/30 | 30/30 | 0/30 |
| 10 | 0/30 | 30/30 | 0/30 |
| 12 | 0/30 | 30/30 | 0/30 |
| 14 | 0/30 | 30/30 | 0/30 |
| 16 | 0/30 | 30/30 | 0/30 |
| 18 | 0/30 | 30/30 | 0/30 |
| 20 | 0/30 | 30/30 | 0/30 |
| 24 | 0/30 | 27/30 | 0/30 |

At the chosen 12-pixel threshold:

- 30/30 teleportations detected immediately at timestep 41.
- 0/30 clean episodes contained a false consensus alert.
- 0/30 moved episodes contained an additional consensus alert.

Camera consecutive-frame measurement availability:

| Camera | Clean | Moved |
|---|---:|---:|
| Top | 86.0% | 87.0% |
| Angle | 99.8% | 99.7% |

**Decision:** Retain the original 12-pixel threshold for subsequent held-out evaluation rather than tuning it further on the same calibration dataset.

Limitations:

- All calibration teleportations occurred after timestep 40.
- The cube was typically stationary before perturbation.
- The same pose seed creates matched initial-position sets across checkpoints, so the 30 moved rollouts are not all independent cube configurations.
- Strict two-camera agreement may miss displacements during occlusion or grasping.
- These results measure event detection, not improvements in task success.

### 18. Automatic temporal-ensemble reset implementation

Created:

`experiments/evaluate_auto.py`

This file was derived from the diagnostic evaluator, while preserving the original evaluators.

New mode:

`--mode auto`

New argument:

`--detector-threshold 12`

Mechanism:

1. Read current `top` and `angle` observations.
2. Locate the cube independently in both views.
3. Calculate the two consecutive-frame displacement measurements.
4. If both exceed 12 pixels, set `first_allowed_step = step`.
5. ACT generates its new prediction chunk.
6. Temporal ensembling excludes all predictions generated before `first_allowed_step`.
7. Continue execution using the original TE decay m = +0.01.

The automatic reset executes before selecting the action for the detected timestep.

The simulator's teleportation time is used to construct the evaluation disturbance, **not to trigger automatic resetting**.

The oracle mode instead uses privileged event timing and serves as an upper-reference method under this test protocol.

Automatic reset events are saved in:

`reset_episodeXXX.json`

Camera measurements are saved in:

`detector_episodeXXX.csv`

### 19. Automatic-reset pilot — Slurm job 1118747

Pilot configuration:

- Model seed: 0.
- Pose seed: 2500.
- Two episodes per condition.
- Teleportation after timestep 40.
- Total: eight rollout evaluations.

| Condition | Success |
|---|---:|
| Clean + auto reset | 2/2 |
| Moved + original TE | 0/2 |
| Moved + auto reset | 1/2 |
| Moved + oracle reset | 1/2 |

Automatic detector triggers:

- Episode 0: step 41, top = 52.23 px, angle = 49.37 px.
- Episode 1: step 41, top = 43.99 px, angle = 42.47 px.

No automatic resets occurred in the two clean episodes.

Automatic and oracle resetting produced the same success/failure outcomes on the two moved episodes. Both succeeded on episode 1 and failed on episode 0.

**Interpretation:** The implementation behaves correctly in this small pilot, and automatic resetting matches the oracle's event timing. Two episodes are not sufficient to establish a statistically meaningful recovery improvement.

### 20. Held-out automatic-reset evaluation — SUBMITTED, RESULTS PENDING

**Slurm array job ID: 1118759**

Submission date: November 23/24, 2026.

Experiment script:

`experiments/run_auto_heldout.sbatch`

Configuration:

- Partition: P100.
- GPU allocation: one GPU per task.
- Array: tasks 0–17.
- Maximum concurrent tasks: 2 (`--array=0-17%2`).
- Three pretrained checkpoints (seeds 0, 1, 2).
- Six conditions per checkpoint.
- Fifty episodes per condition.
- Pose seed: 3000 (held out from calibration and pilot).
- Teleportation after timestep 40.
- Automatic-reset threshold: 12 pixels.
- Total scheduled rollout evaluations: 900.

Conditions:

| Condition ID | Environment | TE mode |
|---:|---|---|
| 0 | Clean | Original |
| 1 | Clean | Automatic reset |
| 2 | Teleported | Original |
| 3 | Teleported | Newer weighting |
| 4 | Teleported | Automatic reset |
| 5 | Teleported | Oracle reset |

Slurm array mapping:

`model_seed = task_id // 6`

`condition_id = task_id % 6`

Results directory:

`outputs/results/auto_heldout/`

Job logs:

`outputs/logs/auto_heldout_1118759_<task_id>.log`

At the last observed status check:

- Tasks 0 and 1 were running.
- Tasks 2–17 were pending.
- The pending reason was `JobArrayTaskLimit`, which is expected with the two-task concurrency limit.
- Final results had **not yet been retrieved**.

Slurm continues managing the submitted tasks after disconnecting from SSH.

Useful commands when resuming:

```bash
cd ~/act_adaptive_te

sacct -X -j 1118759 \
  --format=JobID,State,ExitCode,Elapsed

squeue -r -u "$USER"

grep -H -E 'Success rate:|AUTO_RESET|HELD-OUT TASK COMPLETED' \
  outputs/logs/auto_heldout_1118759_*.log
```

Do not relaunch the campaign unless jobs failed and require recovery.

### 21. Analysis required after the held-out campaign finishes

For each condition and model checkpoint:

1. Calculate the success count and success rate.
2. Aggregate rates across all three checkpoint seeds.
3. Compare automatic resetting against original TE, newer weighting, and oracle resetting.
4. Measure paired recovered and regressed episodes.
5. Analyze reset timestamps and false reset events.
6. Verify whether the automatic method detected all perturbations.
7. Report variability across checkpoints and appropriate uncertainty intervals.
8. Create figures comparing clean performance and teleportation recovery.
9. Record any episodes where automatic and oracle results disagree.

Previous performance reference on pose seed 1000:

- Clean original: 90.7%.
- Clean newer: 85.3%.
- Moved original: 36.7%.
- Moved newer: 53.3%.
- Moved oracle: 88.7%.

These are historical reference values, **not the results of the new job 1118759**.

Main research objective: determine whether automatic multi-view resets can approach oracle-reset performance without degrading normal-task success.

### 22. Planned robustness study — Randomized teleportation timings

An important future extension requested during the discussion is to **stop always teleporting the cube after timestep 40**.

Instead, test disturbances at multiple reproducible or randomly sampled timesteps.

Motivation:

The current task is comparatively easy for the detector because the cube is usually stationary and unobstructed at the perturbation moment.

Later perturbations may occur during:

- Approach toward the cube.
- Grasping.
- Lifting and transportation.
- Bimanual handover.

Potential experiments:

1. Test several fixed teleportation timesteps.
2. Test reproducibly randomized teleportation times.
3. Compare detection recall, false alarms, and detection delays across manipulation phases.
4. Compare original, automatic, and oracle temporal ensembling.
5. Investigate when the cube becomes occluded or naturally moves enough to produce consensus alerts.
6. Distinguish detector failure from ACT's inability to recover even after a correctly timed reset.

**Important implementation consideration:** The existing evaluator accepts one `--teleport-step` value for the entire run. Per-episode randomized timesteps are not yet implemented.

Also, teleporting an object during grasping or handover may be physically unrealistic or create an unsolvable scene. We should define valid perturbation rules and report phase-specific feasibility before making conclusions about robustness.

The random-timestep study should occur after the current held-out campaign, without changing its parameters.

### 23. Other possible extension — ACT prediction disagreement

An additional research idea is to detect when ACT's newly generated action predictions disagree with predictions stored in its temporal ensemble.

Potential disagreement signal:

Distance between the newest predicted action and older predictions targeting the same execution timestep.

Advantages:

- Does not require an explicit cube-localization module.
- Can reuse predictions ACT already computes.
- May transfer more naturally between different camera configurations.

Potential disadvantages:

- Normal manipulation may also produce prediction disagreement.
- ACT may fail to recognize a displacement and therefore show little disagreement.
- Thresholds and normalization require careful evaluation.

Possible future comparison:

- Single-camera detector.
- Two-camera consensus detector.
- Prediction-disagreement detector.
- Hybrid visual + action-disagreement detector.

This remains a proposal, **not an implemented or evaluated method**.

### 24. Team coordination and final deliverables

Teammate's ongoing directions:

- Recovery-demonstration training.
- Camera dropout.
- Image augmentation.

Our current directions:

- Temporal-ensemble weighting experiments.
- Oracle and automatic reset.
- Visual change detection.
- Multi-camera disturbance detection.
- Spatial OOD generalization.
- Scripted-expert comparison.

Potential combined experiment:

Evaluate automatic resetting on a compatible recovery-trained checkpoint supplied by the teammate.

Poster date: December 3, 2026.

Before the poster:

- Finalize held-out automatic-reset results.
- Decide whether randomized-timestep robustness is feasible within the remaining time.
- Generate experiment figures and tables.
- Compare and integrate the teammate's findings.
- Explain the distinction between simulated auxiliary cameras and the real ALOHA camera setup.
- Document experimental limitations.
- Prepare the report and poster.

### 25. Immediate next action when resuming

**Check Slurm array job 1118759.**

If all 18 tasks completed successfully, analyze the 900 rollout evaluations and compare success rates and paired outcomes.

Do not overwrite previous results or assume that the held-out evaluation reproduces the earlier pilot's outcomes.

After that, update this journal with the final held-out findings and proceed to randomized teleportation timing experiments.

---

## 2026-11-28 — Held-Out Findings and Two Robustness Campaigns

### Main held-out result (Slurm array 1118759)

Three pretrained ACT checkpoints, model seeds 0/1/2, pose seed 3000,
50 matched episodes per seed and condition (900 evaluations in total).
The simulator teleported the cube after control step 40. Two fixed camera
views (`top`, `angle`) supplied a 12-pixel, same-frame consensus trigger.

| Condition | Seed 0 | Seed 1 | Seed 2 | Overall |
|---|---:|---:|---:|---:|
| Clean original | 44/50 | 42/50 | 43/50 | 129/150 = 86.0% |
| Clean automatic | 44/50 | 42/50 | 43/50 | 129/150 = 86.0% |
| Moved original | 9/50 | 30/50 | 16/50 | 55/150 = 36.7% |
| Moved newer | 13/50 | 36/50 | 29/50 | 78/150 = 52.0% |
| Moved automatic | 41/50 | 40/50 | 42/50 | 123/150 = 82.0% |
| Moved oracle | 43/50 | 40/50 | 43/50 | 126/150 = 84.0% |

Automatic vs original: +45.3 percentage points with displacement.
Automatic vs oracle: -2.0 percentage points with displacement.
Clean original and clean automatic had identical success outcomes for
all 150 matched episodes and zero automatic false-reset events.

The automatic detector triggered at timestep 41 in 147/150 displaced
rollouts; the other 3 were missed, all at episode index 47 with the same
pose/target across the three checkpoints. At that event the top-camera
centroid moved 24.44 px, while the angle-camera centroid moved 10.08 px
(below the retained 12 px threshold). Of those three misses, two had an
oracle-success/automatic-failure outcome and one succeeded under both.

Across all seeds there were five automatic/oracle outcome disagreements:
seed0 episode16 (reset at 41; auto failed); seed0 episode47 (missed;
auto failed); seed2 episode5 (reset at 41; auto succeeded and oracle failed);
seed2 episode12 (reset at 41; auto failed); seed2 episode47 (missed;
auto failed). The other three disagreements despite matching reset timing
remain unexplained. Source inspection found no obvious off-by-one reset
bug. Run-to-run numerical variation is plausible but unconfirmed. We
will preserve these results and move on; do not describe reproducibility
as a proven cause. A retrospective 10 px threshold would detect all 150
teleports in the held-out recordings, but adopting it as a new primary
threshold would constitute test-set tuning. Primary threshold stays 12 px.

### Responsibility split and priorities

Our work: (1) randomized teleportation timing, (2) displacement magnitude.
Teammate: other training and robustness extensions, including recovery
demonstrations, image augmentation and camera dropout.

### Experiment A: randomized teleportation timing — PENDING

- Three windows: early steps 20–50, middle steps 90–130, late steps 180–240.
- Reproducibly sample one event step per episode, independently of ACT's
  model seed and evaluation mode, using schedule seed 7100.
- Initial and target cube poses are paired across original, auto and oracle.
- Three ACT seeds × three methods × three windows × ten episodes = 270 rollouts.
- Pose seed 4100. Two-camera automatic threshold remains fixed at 12 px.
- Later teleportations are controlled stress tests and can be unphysical
  while the cube is grasped or lifted; do not claim hardware realism.
- Record per-episode teleport step, reward before teleport, success after
  teleport, camera/reset events, and actual physical displacement.
- Analyze post-teleport success and explicitly report episodes that had
  already completed the task before teleportation.

### Experiment B: disturbance magnitude — PENDING

- Hold teleportation after step 40 to isolate displacement size.
- Nominal horizontal displacement radii: 0.02, 0.05, 0.10 m.
- Sample directions reproducibly and keep targets within the original
  x=[0,0.2], y=[0.4,0.6] table sampling region.
- Three ACT seeds × three methods × three magnitudes × ten episodes =
  270 rollouts. Pose seed 5100; automatic threshold fixed at 12 px.
- Targets are constructed relative to initial sampled pose; additionally
  record actual displacement from the cube's physical pre-teleport state.
- Compare detection, false/missed resets, post-teleport success, and oracle
  recovery by magnitude. Smaller displacements may not invalidate plans.

### Implementation and next actions

Create a separate `experiments/evaluate_robustness.py` based on the verified
`evaluate_auto.py`, preserving prior evaluators. Submit the new independent
Slurm study arrays using `experiments/run_robustness.sbatch`. Group outputs
under `outputs/results/robustness_timing/` and
`outputs/results/robustness_magnitude/`. Never overwrite previous results.

After completion, use `experiments/summarize_robustness.py` with the actual
array job IDs. Compare original/auto/oracle in each stratum using paired
post-teleport results. Report that time windows are NOT guaranteed to be
specific grasp/handover phases; determine observed task progress separately.

Poster session: 2026-12-03. Prioritize robust, reproducible figures and
final analysis over any new extensive training campaign.

## 2026-11-28 — Version 3 horizontal-only evaluation relaunch (planned)

The original teleportation implementation used a pre-sampled target cube pose, including its initial z=0.05 m. The cube typically settled 0.030 m before teleportation, causing an unplanned ~3 cm vertical lift. We preserve the earlier results as a benchmark of their actual 3D relocations, not as horizontal-only experiments. The earlier post-hoc 2/5/10 cm run confirmed 2/5/10 cm XY shifts plus exactly 3 cm z. Job 1126640 was requested for cancellation before the clean relaunch; its partial artifacts, if any, are historical only.

The new immutable v3 experiment scripts are `experiments/v3_*.py` and `experiments/v3_*.sbatch`. Existing scripts and trained checkpoints are untouched. V3 uses the sampled current cube pose and preserves current z and quaternion, while applying only the intended XY relocation. Cube velocity is zeroed, consistent with the older disturbance setup. Every episode records the realized XY and Z displacement, initial pose, teleport step, cube contacts, pre-teleport reward, pre-completion, detection events, and success after teleportation.

V3 planned studies: (1) 900-rollout held-out re-evaluation with both clean controls and four disturbed methods at t=40, preserving original XY targets and pose seed 3000; (2) 270-rollout exact 2/5/10 cm horizontal-magnitude study, matched per-episode directions and seed 6100; (3) 270-rollout timing study with 10 cm horizontal displacement from current pose, windows 20–50, 90–130, 180–240, pose seed 4100; (4) independent 60-rollout clean-versus-relocated detector diagnostic using pose seed 2000. All retain detector threshold 12 px and ACT inference configuration. A 28-rollout GPU pilot gates all four full campaigns.

Methodological limitations: 10 cm shifts at late manipulation stages can move the cube out of the initial spawn XY bounds; these are logged, not silently clipped. The cube may be held by the grippers or the task may already be completed at late teleport steps. Velocity reset and forced position change are artificial interventions. The top+angle detector uses an auxiliary camera not supplied to the ACT policy. The 12 px threshold is fixed rather than retuned on held-out data. Report clean success over the episode and disturbed success after the teleport separately; do not claim perfect determinism from GPU reruns.

Slurm jobs, measured outcomes and code hashes should be added below once the campaigns complete.


## 2026-11-29 — FINAL V3 corrected horizontal-disturbance campaign (complete)

### Why V3 was necessary; provenance of the older results

During review of `experiments/evaluate_robustness.py` and the earlier
teleportation evaluators, we discovered that their relocation targets
retained the cube's *initial* z coordinate. By teleportation, the cube had
settled approximately 0.030 m under gravity; the original teleportation
therefore added an unintentional ~3 cm vertical lift to the planned XY
movement. Confirmed directly in original magnitude result records:

| Nominal XY displacement | Actual XY | Actual Z | Actual 3D displacement |
|---|---:|---:|---:|
| 2 cm | 2.000 cm | +3.000 cm | 3.606 cm |
| 5 cm | 5.000 cm | +3.000 cm | 5.831 cm |
| 10 cm | 10.000 cm | +3.000 cm | 10.440 cm |

Do **not** relabel those earlier studies as horizontal-only; they remain
valid measurements under an abrupt **3D repositioning** intervention.
The original 900-rollout held-out campaign (`1118759`) gave disturbed
success: original 55/150 (36.7%), newer 78/150 (52.0%), auto 123/150
(82.0%), oracle 126/150 (84.0%). Clean original/auto: 129/150 (86.0%)
each. Its results are preserved, not silently replaced or retroactively
reinterpreted as intentional horizontal-only manipulation.

V3 creates separate experiment scripts/results, retains existing ACT
checkpoints and the original source, and corrects the intervention by
preserving the cube's **current physical z and quaternion** at the moment
of teleportation. In fixed held-out trials it retains the originally
sampled XY destination; in magnitude/timing trials it adds a controlled
XY offset relative to the **current** cube pose. All V3 disturbed
rollouts passed the z-displacement check (|delta_z| < 1e-9 m), and
magnitude/timing trials passed their exact XY-distance checks.
The intervention still sets the cube's linear/angular velocity to zero;
this is an explicit modeling choice, not a pure position-only physical
push. Camera `angle` is an auxiliary viewpoint for the detector; ACT
policy inference uses `top` only. Detector threshold remains frozen at
**12 px in both top and angle** (consecutive-observation centroid jump).

### Runs, files and validation

- V3 tag: `20261128T173659Z_3258876`.
- Slurm: pilot `1126674` (COMPLETED 0:0, 12m30s); independent detector
  calibration `1126678`; held-out array `1126675`; magnitude array
  `1126676`; randomized-timing array `1126677`.
- Output directory: `outputs/results/v3_horizontal/20261128T173659Z_3258876/`.
- Analysis: `experiments/v3_summarize.py --tag 20261128T173659Z_3258876`.
- Final files: `v3_all_results.csv`, `v3_all_results.json` in that output
  directory, and `outputs/logs/v3_horizontal/summary_20261128T173659Z_3258876.txt`.
- **ALL CHECKS PASSED: 78 complete configurations, 1,500 rollouts**:
  held-out 18 runs/900 rollouts; calibration 6/60; magnitude 27/270;
  timing 27/270. Full scripts and outputs are preserved under the V3 tag.
- Pilot geometry validation passed all 14 configurations. The initial
  summarizer failed an exact-float pairing assertion for `planned_xy`.
  Investigated raw data before changing code: maximum direction
  difference was `2.2204460492503131e-16`, whereas starts and event steps
  matched exactly. Replaced only relevant floating-point direction
  equality checks with absolute tolerance `1e-12`, zero relative
  tolerance. Backup: `experiments/v3_summarize.py.before_pairing_fix`.
  Re-running the summary then passed *all* completeness, pairing,
  displacement, and detection checks. No GPU reruns were required for
  this reporting-only numerical precision issue.

### A. Held-out fixed-timestep benchmark — PRIMARY RESULT

Three ACT checkpoint seeds (0, 1, 2), 50 episodes per seed/method,
pose seed 3000, relocate cube after control step 40. All disturbed
successes below are **max reward achieved after teleportation**;
clean success uses max reward anywhere in the episode.

| Condition | Successes | Success rate |
|---|---:|---:|
| Clean original TE | 129/150 | 86.0% |
| Clean automatic reset | 129/150 | 86.0% |
| Relocated original TE (+0.01 decay) | 53/150 | 35.3% |
| Relocated newer TE (-0.01 decay) | 80/150 | 53.3% |
| Relocated automatic reset | **124/150** | **82.7%** |
| Relocated oracle reset | 124/150 | 82.7% |

- Automatic versus original: **+47.3 percentage points**,
  **71** paired failures rescued and **0** paired regressions.
- Automatic detected **150/150** relocations exactly on time
  (observation step 41); **0** extra resets in those episodes.
- Clean original and automatic success counts were identical, with
  **0** detector resets in the 150 clean automatic episodes.
- Automatic matches oracle **aggregate** success 124/150; identical
  counts alone do not prove every episode outcome or trajectory was
  identical. Avoid claiming perfect deterministic replay.
- In contrast to older 3D-relocation results, these numbers establish
  the improvement for corrected **horizontal-only relocation**.

### B. Independent two-camera detector validation

Calibration used pose seed 2000, 10 cases per checkpoint seed (30 clean
and 30 fixed horizontal relocation), distinct from held-out pose seed
3000. Existing 12 px threshold was held fixed, not selected on test
outcomes.

- Correct on-time relocation detections: **30/30**, at observation
  step 41; additional resets: **0**.
- False-triggered clean episodes: **0/30**.
- Task success was **24/30** in clean and **24/30** in relocated
  calibration conditions; these are task outcomes, not detection recall.
- These are 30 runs across only 10 pose instances per checkpoint seed;
  do not generalize this as perfect detection for arbitrary poses,
  smaller magnitudes or later manipulation stages.

### C. Controlled horizontal-displacement magnitude robustness

Three checkpoint seeds, 10 episodes per seed/method/magnitude, pose seed
6100, event step 40. The cube is offset from its physical current XY
location by precisely 2/5/10 cm; current z and quaternion retained.
Starting poses and unit directions are matched across the three
magnitudes and all three inference methods. Threshold remains 12 px.

| Horizontal shift | Original TE | Automatic reset | Oracle reset | On-time auto detection |
|---|---:|---:|---:|---:|
| 2 cm | 27/30 = 90.0% | 27/30 = 90.0% | 28/30 = 93.3% | 0/30 |
| 5 cm | 23/30 = 76.7% | 27/30 = 90.0% | 27/30 = 90.0% | 30/30 |
| 10 cm | 19/30 = 63.3% | **30/30 = 100.0%** | 30/30 = 100.0% | 30/30 |

- Auto vs original paired differences: 2 cm +0/-0; 5 cm +5/-1
  (net +4); 10 cm +11/-0.
- Automatic extra resets: **0** for each magnitude. No trials had
  completed before teleport; none had targets outside the recorded
  spawn XY region.
- 2 cm changes are below the detector's sensitivity in these sampled
  views, but original TE already succeeds frequently. 5 and 10 cm
  changes are all detected at step 41 and auto achieves the same
  aggregate successes as oracle. Do not treat 5 cm as a universal
  threshold: camera projection, viewpoint and sampled poses matter.
- Small sample (30 per condition), and success is not necessarily
  monotonic across different independent scenario distributions.

### D. Randomized teleportation timing — CONTROLLED 10 cm XY STRESS TEST

Three checkpoint seeds, 10 episodes per seed/method/window, pose seed
4100, timing schedule seed 7100. Same sampled initial poses and nominal
unit directions across methods/windows; event steps independently drawn
per episode from: early 20–50, middle 90–130, late 180–240. Exact
**10 cm horizontal shift from current cube pose** at each event;
current z and quaternion maintained. No vertical lift.

| Window | Original TE | Automatic reset | Oracle reset | On-time auto detection |
|---|---:|---:|---:|---:|
| Early 20–50 | 9/30 = 30.0% | **28/30 = 93.3%** | 28/30 = 93.3% | 30/30 |
| Middle 90–130 | 0/30 = 0.0% | **6/30 = 20.0%** | 6/30 = 20.0% | 22/30 |
| Late 180–240 | 1/30 = 3.3% | 1/30 = 3.3% | 1/30 = 3.3% | 24/30 |

- Auto vs original paired differences: early +19/-0; middle
  +6/-0; late +0/-0. Auto extra resets: **0** in all windows.
- Late includes **5/30** episodes already completed *before* teleport
  and **2/30** teleport targets outside the original spawn XY bounds
  (per method; these are matched cases). Do not interpret post-teleport
  success as task-first-time completion, and separate these events when
  discussing recovery.
- At middle/late steps, the cube may be grasped, in transit, in
  contact or already successfully placed. Zeroing its velocity and
  forcibly changing its pose is a nonphysical perturbation. Despite
  constant displacement size, differences in contact state/task phase
  and potentially target accessibility remain. Even an oracle reset
  only scored 6/30 middle and 1/30 late: resetting stale predictions
  is insufficient when the underlying policy cannot complete recovery.

### Interpretation and why main/magnitude original TE rates differ

The main original TE result is **35.3%**, versus **90.0%, 76.7%,
63.3%** at 2/5/10 cm in the controlled magnitude study. These are not
contradictory results or equivalent test sets:

1. Held-out fixed-timestep uses an *independently sampled XY destination*
   (paired pose seed 3000; at least 5 cm separation in the sampled
   initial XY plan), yielding variable relocations, some >10 cm, and
   potentially challenging destination poses.
2. Magnitude uses controlled current-pose relative 2/5/10 cm shifts
   with matched unit directions, but a **different pose seed (6100)**.
3. Main benchmark includes **150 evaluations per method**; each
   magnitude stratum includes only **30**. Differences also reflect
   which start/destination configurations were sampled, not just
   displacement size.

This explains why the original baseline can be much lower under random
relocation than under smaller, controlled magnitude shifts. **Do not
attribute the entire performance gap to displacement magnitude alone.**

### Scientific claims, limitations, and next actions

Primary defensible claim: Under corrected horizontal relocation at
step 40, automatic multi-view temporal-ensemble resetting improves ACT
success from 53/150 (35.3%) to 124/150 (82.7%), with no loss in clean
aggregate success and on-time detection for all 150 held-out
relocations. The two-camera detector is an auxiliary perception channel;
ACT inference itself only sees the `top` camera.

Complementary evidence: 5 and 10 cm controlled shifts show substantial
recovery improvements; 2 cm is not detected by the fixed rule; middle
and late disturbances remain difficult even for oracle reset. The
method does **not** solve all possible control failures or guarantee
physical realism during grasp/contact.

Avoid overclaims: oracle equality is aggregate, not necessarily
per-trajectory; `success_after_teleport` may include already-completed
tasks in late tests; velocity reset is an artificial intervention;
non-independent same-pose repetitions across checkpoint seeds and
limited 30-episode robustness strata constrain generalization.

**Poster deadline: 2026-12-03.** Preserve original + corrected raw
results, commit/snapshot the fixed summary script, generate plots from
`v3_all_results.csv` and give the teammate the corrected evaluator for
comparison with recovery-trained ACT. Prefer poster analysis and a
verified successful corrected rollout video over any additional large
GPU campaigns unless a specific scientific gap demands one.
