# Charbel's ACT experiments: reproducibility and merge notes

## Scope and provenance

This module integrates the corrected November 28–29, 2026 V3 **horizontal-only** evaluation and older TE/OOD experiments into Marie-José Tannoury's `act-stress-test` repository. The original source snapshots and the final V3 results are preserved separately; do **not** substitute old 3D-relocation numbers for V3 horizontal-only numbers.

- `experiments/charbel/v3/`: authoritative V3 evaluator, deterministic pose/timing plan, HSV 2-camera detector, pairwise summarizer, geometry tests.
- `experiments/charbel/legacy/`: previous TE/OOD and expert evaluation scripts, kept for historical interpretation; these can contain the earlier vertical-lift teleport protocol.
- `experiments/charbel/v3/original_cluster_scripts/`: verbatim original V3 Slurm scripts, hardcoded for `~/act_adaptive_te` and `src/act`; **archive only**, don't run as-is inside this repository.
- `jobs/charbel_v3_{pilot,array,submit}.*`: adapted scripts for this combined repo; **not GPU-tested** with the team's modified `act/` source.
- `results/charbel/`: final V3 summary CSV/JSON and research journal, not raw episodes or large checkpoints.

The raw episode JSONL, detector traces and original pretrained checkpoints were preserved in the independently verified full project archive `ACT_FULL_PROJECT_2026-11-29.tar.gz`, not stored in Git. Refer to the laboratory's private Drive for authorized access. That backup includes the exact ACT source used for the published V3 runs and is the appropriate source for exact independent reruns.

## Why we did NOT overwrite `act/`

The two ACT snapshots have small but important differences in `constants.py`, `imitate_episodes.py`, `policy.py`, `utils.py`, and `record_sim_episodes.py`. The team version adds recovery masking, cube-colour and noise studies, and changes some dataset paths. The original simulations (`sim_env.py`) and DETR architecture are identical in the uploaded snapshots. Our V3 evaluator imports `imitate_episodes.make_policy`, `get_image`, and `sim_env.make_sim_env`, which still exist in the team version. Nevertheless, **running the V3 evaluator against the combined `act/` is not yet a validated reproduction of the existing results**. Test a smoke rollout and compare before making claims of exact numerical reproducibility. The results CSV is from the original frozen cluster source.

## One-rollout smoke test (cluster GPU only)

From the cloned repository root (not a Windows terminal without a Linux GPU):

```bash
export MUJOCO_GL=egl PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/act/detr${PYTHONPATH:+:$PYTHONPATH}"
unset CUBE_COLOR RANDOM_CUBE_COLOR RECOVERY_MASK CAM_DROPOUT AUG TEST_CORRUPT BLACKOUT_T BLACKOUT_LEN MESSY

python experiments/charbel/v3/v3_evaluate.py \
  --code-dir "$PWD/act" \
  --checkpoint-dir /absolute/path/to/cube_scripted_baseline_seed0 \
  --output-dir /absolute/path/to/NEW/unused/smoke_output \
  --model-seed 0 --pose-seed 3000 --rollouts 1 \
  --study fixed --mode auto --detector-threshold 12 --videos 0
```

Checkpoint directory needs `policy_best.ckpt` and `dataset_stats.pkl`. The evaluator refuses existing output directories. A matching dataset is not needed for inference, but the ACT simulator, MuJoCo, PyTorch, torchvision, OpenCV, `dm_control`, and checkpoint dependencies must be available.

**Smoke test checks:** output has `config.json`, `episodes.jsonl`, `summary.json`; `displacement_z_m` near zero; `reset_steps` contains step 41 for a detectable fixed teleport. Do not expect success for every individual episode.

## CPU geometry tests

From the clone's root in an environment with PyTorch and NumPy installed:

```bash
python -m unittest discover -s experiments/charbel/v3 -p v3_test_protocol.py
```

These tests don't run the simulator or load the checkpoints.

## Optional full Slurm campaign on the cluster

Use the adapted `jobs/charbel_v3_*` scripts **only after** a successful GPU smoke test. They schedule another full 1,500-rollout campaign; do not rerun merely to merge source files.

```bash
cd /path/to/act-stress-test
export ACT_REPO_ROOT="$PWD"
export ACT_CODE_DIR="$PWD/act"
export ACT_CHECKPOINT_ROOT="$HOME/act_adaptive_te/checkpoints"
export ACT_PYTHON="$HOME/.conda/envs/act_te/bin/python"
export ACT_V3_ALLOW_FULL_RUN=YES
bash jobs/charbel_v3_submit.sh
```

The Slurm scripts write under `outputs/` (ignored by Git). Each array requests a P100 GPU, and script values may need adapting to the current cluster's policies. `ACT_V3_ALLOW_FULL_RUN=YES` is an explicit opt-in guard. At most one array task per study runs concurrently. Submit from a GPU-cluster-accessible copy of the merged repo, **not** from your Windows OneDrive folder.

If you need to analyze the *existing* 1,500-rollout dataset, copy its full `v3_horizontal/<tag>/` directory separately and run:

```bash
python experiments/charbel/v3/v3_summarize.py \
  --tag 20261128T173659Z_3258876 \
  --root /path/to/outputs/results/v3_horizontal
```

The summarizer requires per-episode JSONL/configs (not just the summary CSV/JSON).

## Original versus corrected protocols

Original intervention: position target was built from initialization pose, so at t=40 the object was also raised approximately 3 cm after settling. V3 corrected intervention: preserve instantaneous cube height/quaternion; hold velocity at zero; perform planned XY target (fixed) or exact 2/5/10 cm horizontal shift (magnitude); timing study applies 10 cm to current pose in windows 20–50, 90–130, 180–240. Some late events occur after success or out of spawn bounds.

The fixed XY main study uses pose seed 3000. Magnitude uses 6100 and timing uses 4100; calibration uses 2000. Detector threshold is fixed at 12 pixels in both views. ACT policy uses only the `top` camera; detector additionally uses `angle`.

## Results and limitations

See `results/charbel/v3_all_results.csv` for 78 configurations / 1500 rollouts, and `results/charbel/experiment_journal.md` for precise historical provenance, including older OOD evaluations. The main 150-episode-per-method held-out result is Original 53/150 (35.3%), Newer 80/150 (53.3%), Auto 124/150 (82.7%), Oracle 124/150 (82.7%); clean 129/150 (86.0%) unchanged. The V3 magnitude and timing studies each evaluate 30 episodes per condition; their success rates are not universal guarantees.

Recovery-trained ACT results reported in the team's README were obtained using an earlier evaluation protocol. **Do not compare them directly with V3 horizontal-only results** without evaluating the recovery models on the same poses and V3 protocol.
