#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%j.log
# Usage: sbatch -J <name> eval_perturb.sh <source_run> <seed> <perturb_t> [same model flags as training]
SRC=$1; SEED=$2; PT=$3; shift 3
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH
cd $HOME/act_exp; export PYTHONPATH=$HOME/act_exp/detr:$PYTHONPATH
CKPT=$HOME/act_ckpt/${SRC}_perturb${PT}${TAG:-}; mkdir -p $CKPT
ln -sf $HOME/act_ckpt/$SRC/policy_best.ckpt $CKPT/policy_best.ckpt
cp $HOME/act_ckpt/$SRC/dataset_stats.pkl $CKPT/
echo "EVAL-ONLY: $SRC | perturb_t=$PT | seed=$SEED | flags: $@"; date; hostname
COMMON="--task_name sim_transfer_cube_scripted --ckpt_dir $CKPT --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 --num_epochs 2000 --lr 1e-5 --seed $SEED"
python -u imitate_episodes.py $COMMON "$@" --perturb_t $PT --eval && cp $CKPT/result_policy_best.txt $CKPT/result_noTE.txt
python -u imitate_episodes.py $COMMON "$@" --perturb_t $PT --eval --temporal_agg && cp $CKPT/result_policy_best.txt $CKPT/result_TE.txt
date
