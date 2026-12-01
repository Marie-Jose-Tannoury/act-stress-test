# Stress-testing Action Chunking with Transformers (ACT)

Marie-José Tannoury, Charbel Abou Kheir — MVA Robotics course, article study (December 2026)

Paper studied: T. Z. Zhao, V. Kumar, S. Levine, C. Finn, *Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware*, RSS 2023. Original code: <https://github.com/tonyzhaozh/act>.

We reproduce ACT on the simulated bimanual cube-transfer task, test the paper's claims, and then
stress-test two assumptions the task never exercises: **reacting to a scene that changes during the
episode**, and **robustness of the visual input**. The poster is maintained separately; the supplied repository snapshot does not contain `poster/poster.pdf`.

## Main results

All numbers are success rates over 50 test episodes per model (temporal ensemble on), averaged over
1–3 training seeds. The reproduction, training and visual-robustness results are in [`results/results.csv`](results/results.csv). The corrected horizontal-relocation study is documented separately in [`results/charbel/v3_all_results.csv`](results/charbel/v3_all_results.csv).

**Reproduction.** Official code and hyper-parameters, 50 scripted demonstrations:
**90.7 ± 2.3 %** over 3 seeds (paper: 86 %).

**The paper's claims**

| What we tested | Cases | Success (%) |
|---|---|---|
| Chunk size | k = 1 / 10 / 50 / 100 / 200 / 400 | 0 / 31 / 81 / 91 / 94 / 90 |
| Temporal ensemble | on / off | 91 / 84 |
| CVAE on clean demos | with / without | 91 / 77 |
| Demos with pauses | ACT / k = 1 / no CVAE | 86 / 8 / 80 |
| Two demo styles | ACT / k = 1 / no CVAE | 100 / 0 / 74 |
| KL weight β | 0 / 1 / 10 / 100 | 18 / 96 / 91 / 92 |
| Number of demos | 5 / 10 / 25 / 50 / 100 / 200 | 32 / 46 / 70 / 91 / 96 / 100 |
| Inputs | no joints / no image / grayscale | 96 / 10 / 72 |
| Decoder | 7 layers (released code reads the 1st) / 1 layer | 91 / 93 |

**Reacting to a moved cube (historical intervention).** The cube was teleported at step 40 using its initially sampled pose, which also introduced an approximately 3 cm vertical lift after the cube had settled. These legacy results are retained for transparency; the corrected V3 study below is our primary horizontal-only benchmark.

| | Success (%) |
|---|---|
| k = 100, cube not moved | 91 |
| k = 100, cube moved | 40 |
| k = 200 / 400, cube moved | 8 / 10 |

Cause: the temporal ensemble gives the largest weight to the oldest chunks, so predictions made
before the move keep driving the arm.

**Primary corrected benchmark: inference-time reset (Charbel Abou Kheir).** V3 preserves the cube's *current* height and orientation when relocating its XY position at t=40. We evaluate three baseline ACT checkpoints over 50 held-out episodes per seed (150 per method), with the fixed **12-pixel, two-view detector** and identical initial poses and planned XY targets across methods.

| Horizontal-only relocation, t=40 | Success | Episodes |
|---|---:|---:|
| Original temporal ensemble | 35.3% | 53/150 |
| Newer-first weighting | 53.3% | 80/150 |
| **Automatic two-view reset** | **82.7%** | **124/150** |
| Oracle reset (known event time) | 82.7% | 124/150 |

Clean success: **86.0% (129/150)** both with and without automatic resetting. Automatic reset detected **150/150 held-out relocations** at the correct observation step with no extra resets. On separate calibration episodes (pose seed 2000), it detected **30/30** fixed relocations and made **0/30** false resets on clean runs.

The automatic detector tracks the red cube in `top` and `angle` camera images using HSV centroid changes, and discards action chunks predicted before an unexpected move. The ACT policy itself still consumes only the `top` camera. The oracle comparison is **aggregate**; the paired main result also showed 71 improvements and no regressions against the original ensemble. This reset extension requires no retraining.

**Horizontal displacement-magnitude robustness** (30 episodes per condition; corrected V3):

| Horizontal shift | Original TE | Automatic reset | Oracle reset | On-time detection |
|---|---:|---:|---:|---:|
| 2 cm | 90.0% | 90.0% | 93.3% | 0/30 |
| 5 cm | 76.7% | 90.0% | 90.0% | 30/30 |
| 10 cm | 63.3% | 100.0% | 100.0% | 30/30 |

**Randomized-timing robustness** (constant 10 cm XY offset; 30 episodes per window):

| Teleport timestep window | Original TE | Automatic reset | Oracle reset | On-time detection |
|---|---:|---:|---:|---:|
| Early 20–50 | 30.0% | 93.3% | 93.3% | 30/30 |
| Middle 90–130 | 0.0% | 20.0% | 20.0% | 22/30 |
| Late 180–240 | 3.3% | 3.3% | 3.3% | 24/30 |

Five late episodes had already completed before relocation; two late targets were outside the original cube spawn region. Teleportation zeros cube velocity in all protocols, which can matter during grasping. These are exploratory timing stress tests, not controlled task-phase comparisons. The fixed 12-pixel threshold is not a universal minimum detectable displacement.

**Results provenance:** [V3 results table](results/charbel/v3_all_results.csv), [complete V3 JSON summary](results/charbel/v3_all_results.json), [experimental journal](results/charbel/experiment_journal.md), and [setup/reproducibility instructions](docs/charbel_reproducibility.md). All V3 results passed 78-configuration, 1,500-rollout validation; the full raw per-episode data are in the separate full-project backup, not tracked in Git.

*Fix in training* (recovery demonstrations, evaluated using the earlier intervention protocol): demos in which the expert recovers from a move first
hurt (identical images precede conflicting actions); masking the post-move actions in the loss
fixes this (normal 66 → 100 %, moved 36 → 50 %). But a plain model trained on the same number of
ordinary demos does as well (96 / 46 %, 1 seed), and with the automatic reset it reaches 98 %
versus 89 % for the recovery model. **In those earlier training comparisons, resetting produced the main gain; more data contributed additional benefits.** The earlier recovery-model comparisons should not be numerically compared with the corrected V3 benchmark without evaluating those models under the same V3 protocol.

**Visual robustness**

| Perturbation at test time | ACT | Fix | With fix |
|---|---|---|---|
| Camera black for 2 s | 15 | camera dropout in training (p = 0.3) | 79 |
| 20-px camera shift | 77 | shift + colour augmentation | 95 |
| Gaussian pixel noise | 7 | + noise augmentation (1 seed) | 98 |
| Blue cube / gray cube | 23 / 6 | random cube colours in training (2 seeds) | 90 / 87 |

**Limitations.** One simulated task, 1–3 seeds per setting, artificial instantaneous perturbations; the V3 reset detector uses an auxiliary `angle` camera unavailable to the top-only policy, and late timing interventions may occur during contact or after success. No corrected-V3 training-model comparison has yet been reported.

## Repository structure

```
act/        ACT code (original MIT licence in act/LICENSE) with our changes, all off by default
patches/    our changes to the original code, one diff per step
jobs/       Slurm scripts used to generate data, train and evaluate (including optional combined V3 launchers)
results/    teammate results.csv and journal.md, plus Charbel’s V3 summary CSV/JSON and journal
experiments/charbel/    V3 reset implementation and labeled historical OOD/TE evaluators
docs/       V3 methods, paths, reproducibility and caveats
poster/     poster (not included in the uploaded ZIP snapshot)
tools/      scripts that regenerate the poster figures from results/results.csv
```

## Our changes to ACT

Patches 03–06 are cumulative (each contains the previous ones). Every change is inactive unless switched on by a command-line flag or an environment variable, so
the default behaviour is the original ACT.

| Switch | Effect | Patch |
|---|---|---|
| `--use_last_dec_layer`, `--dec_layers N` | read the last decoder layer / change the depth | 01 |
| `--no_cvae` | train without the CVAE (z = 0, no KL) | 03 |
| `--input_mode full\|blind\|noqpos\|gray\|half\|quarter` | remove or degrade inputs | 04 |
| `--perturb_t T` | teleport the cube at step T during evaluation | 05, 10 |
| `MESSY=pauses\|multimodal` | generate demos with pauses / two hand-over styles | 03 |
| `RECOVERY=1` | generate demos where the expert recovers from a move | 06 |
| `CAM_DROPOUT=p` | black out training images with probability p | 07 |
| `BLACKOUT_T`, `BLACKOUT_LEN` | black out the camera during evaluation | 07 |
| `AUG=shift,color,noise` | training augmentations | 08–09 |
| `TEST_CORRUPT=dark\|tint\|shift\|noise[std]` | image corruptions at test time | 08, 11 |
| `RECOVERY_MASK=1` | mask post-move actions in the loss (needs `teleports.json`) | 12 |
| `CUBE_COLOR=green\|blue\|...\|r,g,b` | change the cube colour at test time | 13 |
| `RANDOM_CUBE_COLOR=1` | random cube colour per generated demo | 14 |

Patch 10 fixes a one-step stale observation after the teleport (the image was rendered before the
cube moved); results were unchanged within ±2 points.

## Reproducing

1. Install the original ACT environment (`act/conda_env.yaml`, MuJoCo, dm_control). Datasets go to
   `~/act_data` by default, or set `ACT_DATA_DIR`.
2. Generate data, e.g. the 50 scripted demos:
   ```bash
   cd act
   python record_sim_episodes.py --task_name sim_transfer_cube_scripted \
       --dataset_dir ~/act_data/sim_transfer_cube_scripted --num_episodes 50
   ```
   Variants: `jobs/gen_messy.sh`, `gen_recovery100.sh`, `gen_randcolor.sh`, `gen_n100.sh`.
3. Train and evaluate (Slurm, edit the `#SBATCH` lines and paths for your cluster):
   ```bash
   sbatch -J baseline_s0 jobs/train_eval.sh cube_scripted_baseline_seed0 0
   AUG=shift,color sbatch -J aug_s0 jobs/train_eval.sh cube_aug_both_seed0 0
   sbatch -J k50_s0 jobs/train_eval.sh cube_scripted_k50_seed0 0 --chunk_size 50
   ```
4. Test-time conditions and the moved cube:
   ```bash
   sbatch -J cond jobs/eval_cond.sh cube_scripted_baseline_seed0 0 "noqpos blackout dark tint shift noise cubegray"
   sbatch -J move jobs/eval_perturb.sh cube_scripted_baseline_seed0 0 40
   ```
5. Automatic reset: integrated here under [`experiments/charbel/v3/`](experiments/charbel/v3/). Use [`docs/charbel_reproducibility.md`](docs/charbel_reproducibility.md) for a one-rollout smoke test with `--code-dir act/`, checkpoint setup, and Slurm instructions. **The included `jobs/eval_handoff.sh` is a historical launcher for the earlier evaluation protocol; do not treat it as the corrected V3 experiment.**
6. Figures: `python tools/charts.py` regenerates teammate figures from `results/results.csv`. Charbel's V3 results live in `results/charbel/v3_all_results.csv` and are not inputs to those existing figure scripts unless explicitly adapted.

## Credits

ACT code © Tony Z. Zhao et al., MIT licence (`act/LICENSE`). The automatic temporal-ensemble reset, its two-camera HSV detector, V3 benchmark and robustness experiments, and the out-of-distribution position study are by Charbel Abou Kheir (integrated under `experiments/charbel/`). Recovery training, camera-dropout/visual-augmentation and appearance experiments are contributed by Marie-José Tannoury. Both authors contributed to the article study and poster.
Figures 1, 4 and 5 of the poster (`fig1_aloha`, `fig4_architecture`, `fig5_chunking_te`) are
taken from Zhao et al. (2023).
