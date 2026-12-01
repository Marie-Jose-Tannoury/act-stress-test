#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00

set -euo pipefail

root="$HOME/act_adaptive_te"
count=${1:?Specify episode count}

case "${SLURM_ARRAY_TASK_ID:?Use a 0-1 job array}" in
    0) region=x-low-near ;;
    1) region=x-high-near ;;
    *) echo "Invalid array task" >&2; exit 2 ;;
esac

export MUJOCO_GL=egl
export MPLBACKEND=Agg
export PYTHONNOUSERSITE=1
export PYTHONPATH="$root/src/act:$root/experiments:$root/src/act/detr${PYTHONPATH:+:$PYTHONPATH}"

cd "$root"

"$ACT_PYTHON" -u experiments/eval_scripted_expert.py \
    --region "$region" \
    --rollouts "$count" \
    --output-dir "$root/outputs/results/scripted_expert/${region}_n${count}_${SLURM_JOB_ID}"
