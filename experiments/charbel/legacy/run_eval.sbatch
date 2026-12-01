#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00

set -eo pipefail

stage=${1:?Usage: sbatch [options] run_eval.sbatch smoke|adaptive|ood|ood-far}
root=${ACT_ROOT:-$HOME/act_adaptive_te}
study_dir=${ACT_STUDY_DIR:-$root/experiments}
code_dir=${ACT_CODE_DIR:-$root/src/act}
checkpoint_root=${ACT_CHECKPOINT_ROOT:-$root/checkpoints}
output_root=${ACT_OUTPUT_ROOT:-$root/outputs/results/act_study}
pose_seed=${ACT_POSE_SEED:-1000}
index=${SLURM_ARRAY_TASK_ID:-0}

export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
if [[ -n ${ACT_PYTHON:-} ]]; then
    python_cmd=$ACT_PYTHON
else
    module load miniconda3/25.5.1
    source activate aloha
    python_cmd=python
fi
export PYTHONPATH="$code_dir/detr${PYTHONPATH:+:$PYTHONPATH}"
unset CAM_DROPOUT AUG TEST_CORRUPT BLACKOUT_T BLACKOUT_LEN
cd "$root"

date -Is
hostname
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

run_eval() {
    local seed=$1 region=$2 mode=$3 scenario=$4 count=$5 videos=$6
    local job_id=${SLURM_JOB_ID:?Submit this script through sbatch.}
    local run_dir="$output_root/${stage}_${scenario}_${region}_${mode}_s${seed}_p${pose_seed}_${job_id}"
    local -a teleport=()
    if [[ $scenario == moved ]]; then
        teleport=(--teleport-step 40)
    fi
    "$python_cmd" -u "$study_dir/evaluate.py" \
        --code-dir "$code_dir" \
        --checkpoint-dir "$checkpoint_root/cube_scripted_baseline_seed$seed" \
        --output-dir "$run_dir" --model-seed "$seed" --pose-seed "$pose_seed" \
        --rollouts "$count" --region "$region" --mode "$mode" --videos "$videos" "${teleport[@]}"
}

case $stage in
    smoke)
        run_eval 0 id original clean 2 0
        run_eval 0 id original moved 2 0
        run_eval 0 id newer moved 2 0
        run_eval 0 id reset moved 2 1
        run_eval 0 x-low-near original clean 2 1
        ;;
    adaptive)
        if (( index > 14 )); then echo 'Use --array=0-14 for adaptive.' >&2; exit 2; fi
        variants=(original newer original newer reset)
        scenarios=(clean clean moved moved moved)
        variant=$(( index % 5 ))
        run_eval "$(( index / 5 ))" id "${variants[variant]}" "${scenarios[variant]}" 50 0
        ;;
    ood|ood-far)
        if (( index > 5 )); then echo 'Use --array=0-5 for OOD.' >&2; exit 2; fi
        side=(low high)
        distance=near
        if [[ $stage == ood-far ]]; then distance=far; fi
        run_eval "$(( index / 2 ))" "x-${side[index % 2]}-$distance" original clean 50 0
        ;;
    *) echo "Unknown experiment stage: $stage" >&2; exit 2 ;;
esac

date -Is
