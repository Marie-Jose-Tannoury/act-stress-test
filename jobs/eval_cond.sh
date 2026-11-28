#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%j.log
# Usage: [EVAL_MODES="noTE TE"] sbatch -J <name> eval_cond.sh <source_run> <seed> "<cond1 cond2 ...>" [same model flags as training]
# conds: noqpos   = joint positions zeroed at test time (patch 04)
#        blackout = camera black for t in [100, 200)   (patch 07)
#        dark | tint | shift | noise = image corruption at test time (patch 08)
# Results: ~/act_ckpt/<source_run>_<cond>/result_noTE.txt and result_TE.txt
SRC=$1; SEED=$2; CONDS=$3; shift 3
MODES=${EVAL_MODES:-"noTE TE"}
TASK=${TASK:-sim_transfer_cube_scripted}
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH
cd $HOME/act_exp; export PYTHONPATH=$HOME/act_exp/detr:$PYTHONPATH
# never let training-time variables from the submitting shell leak into evaluation
unset CAM_DROPOUT AUG TEST_CORRUPT BLACKOUT_T BLACKOUT_LEN
echo "EVAL-COND: $SRC | conds=$CONDS | modes=$MODES | seed=$SEED | task=$TASK | flags: $@"; date; hostname
[ -f $HOME/act_ckpt/$SRC/policy_best.ckpt ] || { echo "ERROR: no checkpoint for $SRC"; exit 1; }
COMMON_BASE="--task_name $TASK --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 --num_epochs 2000 --lr 1e-5 --seed $SEED"
for C in $CONDS; do
  ENVS=""; XFLAG=""
  case $C in
    noqpos)                XFLAG="--input_mode noqpos" ;;
    blackout)              ENVS="BLACKOUT_T=100 BLACKOUT_LEN=100" ;;
    dark|tint|shift|noise*) ENVS="TEST_CORRUPT=$C" ;;
    cube*) ENVS="CUBE_COLOR=${C#cube}" ;;
    *) echo "UNKNOWN COND $C - skipped"; continue ;;
  esac
  CKPT=$HOME/act_ckpt/${SRC}_${C}; mkdir -p $CKPT
  ln -sf $HOME/act_ckpt/$SRC/policy_best.ckpt $CKPT/policy_best.ckpt
  cp $HOME/act_ckpt/$SRC/dataset_stats.pkl $CKPT/
  for M in $MODES; do
    TA=""; [ "$M" = "TE" ] && TA="--temporal_agg"
    echo "=== COND=$C MODE=$M ENV=[$ENVS] $(date)"
    env $ENVS python -u imitate_episodes.py $COMMON_BASE --ckpt_dir $CKPT "$@" $XFLAG --eval $TA \
      && cp $CKPT/result_policy_best.txt $CKPT/result_$M.txt
  done
done
date
