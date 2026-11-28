#!/bin/bash
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=/path/to/home/act_logs/slurm_%x_%j.log
export PYTHONNOUSERSITE=1 MUJOCO_GL=egl
module load miniconda3/25.5.1
source activate aloha
export PATH=$HOME/.conda/envs/aloha/bin:$PATH
cd $HOME/act_exp; export PYTHONPATH=$HOME/act_exp/detr:$PYTHONPATH
date; hostname
python -u record_sim_episodes.py --task_name sim_transfer_cube_scripted --dataset_dir $HOME/act_data/sim_transfer_cube_scripted_200 --num_episodes 100
date
