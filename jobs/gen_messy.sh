#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%j.log
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH; echo "PYTHON: $(which python)"
cd $HOME/act_exp; export PYTHONPATH=$HOME/act_exp/detr:$PYTHONPATH
date; hostname
for mode in pauses multimodal; do
  echo "=== GENERATING: $mode ==="
  MESSY=$mode python -u record_sim_episodes.py --task_name sim_transfer_cube_scripted --dataset_dir $HOME/act_data/sim_transfer_cube_$mode --num_episodes 50
  for i in 0 1 2 3; do
    python -u visualize_episodes.py --dataset_dir $HOME/act_data/sim_transfer_cube_$mode --episode_idx $i
  done
done
date
