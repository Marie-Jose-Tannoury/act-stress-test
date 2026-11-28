# Stress-testing Action Chunking with Transformers (ACT)

Marie-José Tannoury, Charbel Abou Kheir — MVA Robotics course, article study (December 2026)

Paper studied: T. Z. Zhao, V. Kumar, S. Levine, C. Finn, *Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware*, RSS 2023. Original code: <https://github.com/tonyzhaozh/act>.

We reproduce ACT on the simulated bimanual cube-transfer task, test the paper's claims, and then
stress-test two assumptions the task never exercises: **reacting to a scene that changes during the
episode**, and **robustness of the visual input**. The poster is in [`poster/poster.pdf`](poster/poster.pdf).

## Main results

All numbers are success rates over 50 test episodes per model (temporal ensemble on), averaged over
1–3 training seeds. Full per-run results are in [`results/results.csv`](results/results.csv).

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

**Reacting to a moved cube.** The cube is teleported to a new position at step 40.

| | Success (%) |
|---|---|
| k = 100, cube not moved | 91 |
| k = 100, cube moved | 40 |
| k = 200 / 400, cube moved | 8 / 10 |

Cause: the temporal ensemble gives the largest weight to the oldest chunks, so predictions made
before the move keep driving the arm.

*Fix at test time* (Charbel Abou Kheir, held-out protocol, 3 seeds × 50 episodes): a two-camera
detector flags the jump of the red cube and the ensemble is reset.

| Cube moved at t = 40 | Success (%) |
|---|---|
| Original ensemble | 36.7 |
| Newer-first weights | 52.0 |
| **Automatic reset (detector)** | **82.0** |
| Reset at the known move time (oracle) | 84.0 |

The detector caught 147/150 moves, with no false alarm in 150 clean episodes.

*Fix in training* (recovery demonstrations): demos in which the expert recovers from a move first
hurt (identical images precede conflicting actions); masking the post-move actions in the loss
fixes this (normal 66 → 100 %, moved 36 → 50 %). But a plain model trained on the same number of
ordinary demos does as well (96 / 46 %, 1 seed), and with the automatic reset it reaches 98 %
versus 89 % for the recovery model. **The reset is what restores reactivity; more data adds the rest.**

**Visual robustness**

| Perturbation at test time | ACT | Fix | With fix |
|---|---|---|---|
| Camera black for 2 s | 15 | camera dropout in training (p = 0.3) | 79 |
| 20-px camera shift | 77 | shift + colour augmentation | 95 |
| Gaussian pixel noise | 7 | + noise augmentation (1 seed) | 98 |
| Blue cube / gray cube | 23 / 6 | random cube colours in training (2 seeds) | 90 / 87 |

**Limitations.** One simulated task, 1–3 seeds per setting, artificial (instantaneous) perturbations.

## Repository structure

```
act/        ACT code (original MIT licence in act/LICENSE) with our changes, all off by default
patches/    our changes to the original code, one diff per step
jobs/       Slurm scripts used to generate data, train and evaluate (Télécom Paris cluster)
results/    results.csv (every evaluation) and journal.md (chronological lab notebook)
poster/     poster (LaTeX, Gemini theme) and all its figures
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
5. Automatic reset: the evaluator and detector are in Charbel Abou Kheir's repository
   ([link to be added]); `jobs/eval_handoff.sh` runs our checkpoints through it.
6. Figures: `python tools/charts.py` regenerates every chart of the poster from `results/results.csv`.

## Credits

ACT code © Tony Z. Zhao et al., MIT licence (`act/LICENSE`). The automatic temporal-ensemble reset,
its detector and the out-of-distribution position study are by Charbel Abou Kheir; his code is in
his own repository ([link to be added]).
Figures 1, 4 and 5 of the poster (`fig1_aloha`, `fig4_architecture`, `fig5_chunking_te`) are
taken from Zhao et al. (2023).
