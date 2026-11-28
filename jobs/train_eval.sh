#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%j.log

# Usage: sbatch -J <run_name> train_eval.sh <run_name> <seed> [extra flags]
RUN_NAME=$1; SEED=$2; shift 2
TASK=${TASK:-sim_transfer_cube_scripted}
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH; echo "PYTHON: $(which python)"
CODE_DIR=${CODE_DIR:-$HOME/act_exp}; cd $CODE_DIR; export PYTHONPATH=$CODE_DIR/detr:$PYTHONPATH; echo "CODE_DIR: $CODE_DIR"
CKPT=$HOME/act_ckpt/$RUN_NAME; mkdir -p $CKPT
echo "RUN: $RUN_NAME | TASK: $TASK | SEED: $SEED | EXTRA: $@"
date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader

prune() {  # keep policy_best, policy_last, and epochs 500/1000/1500
  for f in $CKPT/policy_epoch_*_seed_*.ckpt; do
    [ -e "$f" ] || continue
    e=$(basename $f | sed 's/policy_epoch_\([0-9]*\)_seed.*/\1/')
    if [ "${KEEP_EVERY:-0}" -eq 0 ] || [ "$e" -eq 0 ] || [ $((e % ${KEEP_EVERY:-0})) -ne 0 ]; then rm -f "$f"; fi
  done
}
( while true; do sleep 120; prune; done ) & PRUNER=$!

COMMON="--task_name $TASK --ckpt_dir $CKPT --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 --num_epochs 2000 --lr 1e-5 --seed $SEED"

python -u imitate_episodes.py $COMMON "$@" || { kill $PRUNER; exit 1; }
kill $PRUNER; prune; echo "Checkpoints kept:"; ls $CKPT/*.ckpt
rm -f $CKPT/policy_last.ckpt; echo "policy_last removed (storage)"

echo "=== EVAL WITHOUT temporal ensemble ==="
python -u imitate_episodes.py $COMMON "$@" --eval && cp $CKPT/result_policy_best.txt $CKPT/result_noTE.txt
echo "=== EVAL WITH temporal ensemble ==="
python -u imitate_episodes.py $COMMON "$@" --eval --temporal_agg && cp $CKPT/result_policy_best.txt $CKPT/result_TE.txt
date
