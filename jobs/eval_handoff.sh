#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%A_%a.log
# Teammate's evaluator (pose seed 3000) on ~/act_ckpt/<SRC>_seed{0,1,2}
# Usage: sbatch -J handoff --array=0-14%4 eval_handoff.sh recovery100_masked
SRC=$1
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH
ROOT=$HOME/act_teammate_handoff
cd $ROOT; export PYTHONPATH=$ROOT/src/act/detr:$PYTHONPATH
T=$SLURM_ARRAY_TASK_ID; SEED=$((T / 5)); C=$((T % 5))
case $C in
  0) COND=clean; MODE=original;;
  1) COND=clean; MODE=auto;;
  2) COND=moved; MODE=original;;
  3) COND=moved; MODE=auto;;
  4) COND=moved; MODE=reset;;
esac
EXTRA=(); [ $COND = moved ] && EXTRA=(--teleport-step 40)
SRCDIR=$HOME/act_ckpt/${SRC}_seed$SEED
[ -f $SRCDIR/policy_best.ckpt ] || { echo "MISSING $SRCDIR/policy_best.ckpt"; exit 1; }
CK=$ROOT/checkpoints/${SRC}_seed$SEED; mkdir -p $CK
ln -sf $SRCDIR/policy_best.ckpt $CK/policy_best.ckpt
cp $SRCDIR/dataset_stats.pkl $CK/
OUT=$ROOT/outputs/results/compare_${SRC}/${COND}_${MODE}_s${SEED}_p3000
[ -e $OUT ] && { echo "Already done: $OUT"; exit 0; }
python -c "import cv2" || { echo "cv2 missing in aloha env"; exit 1; }
echo "SRC=$SRC SEED=$SEED COND=$COND MODE=$MODE"; date; hostname
python -u experiments/evaluate_auto.py --code-dir $ROOT/src/act --checkpoint-dir $CK \
  --output-dir $OUT --model-seed $SEED --pose-seed 3000 --rollouts 50 --region id \
  --mode $MODE --detector-threshold 12 --videos 0 "${EXTRA[@]}"
date
