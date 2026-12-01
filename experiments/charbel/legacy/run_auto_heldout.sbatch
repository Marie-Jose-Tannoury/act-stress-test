#!/bin/bash
set -euo pipefail

root="$HOME/act_adaptive_te"
cd "$root"

python="$HOME/.conda/envs/act_te/bin/python"

export MUJOCO_GL=egl
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src/act/detr${PYTHONPATH:+:$PYTHONPATH}"

# 18 tasks: 3 model seeds x 6 conditions
task_id="$SLURM_ARRAY_TASK_ID"
model_seed=$((task_id / 6))
condition_id=$((task_id % 6))

case "$condition_id" in
    0) condition=clean; mode=original ;;
    1) condition=clean; mode=auto ;;
    2) condition=moved; mode=original ;;
    3) condition=moved; mode=newer ;;
    4) condition=moved; mode=auto ;;
    5) condition=moved; mode=reset ;;
esac

extra=()
if [ "$condition" = moved ]; then
    extra=(--teleport-step 40)
fi

checkpoint="$root/checkpoints/cube_scripted_baseline_seed${model_seed}"

output="$root/outputs/results/auto_heldout/${condition}_${mode}_s${model_seed}_p3000_${SLURM_ARRAY_JOB_ID}_${task_id}"

echo "=== HELD-OUT EVALUATION ==="
echo "Seed: $model_seed"
echo "Condition: $condition"
echo "Mode: $mode"
echo "Pose seed: 3000"
echo "Rollouts: 50"
echo "Output: $output"

"$python" -u experiments/evaluate_auto.py \
    --code-dir "$root/src/act" \
    --checkpoint-dir "$checkpoint" \
    --output-dir "$output" \
    --model-seed "$model_seed" \
    --pose-seed 3000 \
    --rollouts 50 \
    --region id \
    --mode "$mode" \
    --detector-threshold 12 \
    --videos 0 \
    "${extra[@]}"

echo "HELD-OUT TASK COMPLETED"
