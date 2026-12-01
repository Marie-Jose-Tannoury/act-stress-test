"""Evaluation-only extension for the ACT scripted cube-transfer checkpoint."""

import argparse
import csv
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from study_protocol import X_RANGES, ensemble_action, paired_pose_plan
from visual_detector import locate_cube


TASK = 'sim_transfer_cube_scripted'
DECAYS = {'off': None, 'original': 0.01, 'newer': -0.01, 'newer-strong': -0.05, 'reset': 0.01, 'auto': 0.01}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-dir', required=True, type=Path)
    parser.add_argument('--checkpoint-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--model-seed', required=True, type=int)
    parser.add_argument('--rollouts', default=50, type=int)
    parser.add_argument('--pose-seed', default=1000, type=int)
    parser.add_argument('--region', default='id', choices=X_RANGES)
    parser.add_argument('--mode', default='original', choices=DECAYS)
    parser.add_argument('--teleport-step', type=int)
    parser.add_argument('--videos', default=0, type=int)
    parser.add_argument('--detector-threshold', type=float, default=12.0)
    args = parser.parse_args()
    if args.detector_threshold <= 0:
        parser.error('Detector threshold must be positive.')
    if args.rollouts < 1 or not 0 <= args.videos <= args.rollouts:
        parser.error('Use at least one rollout and between zero and that many videos.')
    if not 0 <= args.pose_seed < 2**32:
        parser.error('The pose seed must be a 32-bit unsigned integer.')
    if args.teleport_step is not None and args.region != 'id':
        parser.error('Use the in-distribution region for the teleport experiment.')
    if args.mode == 'reset' and args.teleport_step is None:
        parser.error('Mode reset requires a teleport step.')
    return args


def load_policy(args, camera_names):
    from imitate_episodes import make_policy

    policy_config = {
        'lr': 1e-5, 'num_queries': 100, 'kl_weight': 10, 'hidden_dim': 512,
        'dim_feedforward': 3200, 'lr_backbone': 1e-5, 'backbone': 'resnet18',
        'enc_layers': 4, 'dec_layers': 7, 'nheads': 8, 'camera_names': camera_names,
        'use_last_dec_layer': False, 'no_cvae': False, 'input_mode': 'full',
    }
    # The vendored DETR builder reparses sys.argv internally.
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], '--eval', '--task_name', TASK, '--policy_class', 'ACT',
                    '--ckpt_dir', str(args.checkpoint_dir), '--seed', str(args.model_seed),
                    '--num_epochs', '2000', '--batch_size', '8']
        policy = make_policy('ACT', policy_config)
    finally:
        sys.argv = original_argv

    checkpoint = args.checkpoint_dir / 'policy_best.ckpt'
    policy.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    policy.cuda().eval()
    with (args.checkpoint_dir / 'dataset_stats.pkl').open('rb') as file:
        stats = pickle.load(file)
    return policy, stats, policy_config['num_queries']


def teleport_cube(env, timestep, target):
    physics = env.physics
    if physics.data.qpos.size != 23:
        raise ValueError('Unexpected cube-transfer simulator state size.')
    old_xyz = physics.data.qpos[-7:-4].copy()
    physics.data.qpos[-7:] = target
    physics.data.qvel[-6:] = 0
    physics.forward()
    # Rebuild the observation now. env.step had rendered the pre-teleport scene.
    observation = env.task.get_observation(physics)
    return timestep._replace(observation=observation), old_xyz


@torch.inference_mode()
def rollout(env, policy, stats, chunk_size, steps, camera_names, args, start, target, video_path, episode):
    from imitate_episodes import get_image
    from sim_env import BOX_POSE

    BOX_POSE[0] = start.copy()
    timestep = env.reset()
    decay = DECAYS[args.mode]
    query_frequency = chunk_size if decay is None else 1
    history = None
    if decay is not None:
        history = torch.zeros((steps, steps + chunk_size, 14), device='cuda')
    first_allowed_step = 0
    rewards = []
    frames = []
    pre_teleport_xyz = None
    previous = {'top': None, 'angle': None}
    detector_rows = []
    reset_events = []

    for step in range(steps):
        row = {'frame': step}

        for camera in ('top', 'angle'):
            point = locate_cube(timestep.observation['images'][camera])
            before = previous[camera]

            if point is not None and before is not None:
                jump = float(np.hypot(
                    point[0] - before[0],
                    point[1] - before[1]
                ))
            else:
                jump = None

            row[f'{camera}_x'] = '' if point is None else point[0]
            row[f'{camera}_y'] = '' if point is None else point[1]
            row[f'{camera}_area'] = '' if point is None else point[2]
            row[f'{camera}_jump'] = '' if jump is None else jump
            previous[camera] = point

        detector_rows.append(row)

        if args.mode == 'auto':
            top_jump = row['top_jump']
            angle_jump = row['angle_jump']

            if (top_jump != '' and angle_jump != ''
                    and top_jump > args.detector_threshold
                    and angle_jump > args.detector_threshold):

                # Exclude every action chunk predicted before this step.
                # The fresh prediction at the current step is retained.
                first_allowed_step = step
                reset_events.append(step)

                print(
                    f'AUTO_RESET episode={episode} step={step} '
                    f'top={top_jump:.2f}px '
                    f'angle={angle_jump:.2f}px',
                    flush=True
                )

        if video_path is not None:
            frames.append(timestep.observation['images'])
        if step % query_frequency == 0:
            qpos = (timestep.observation['qpos'] - stats['qpos_mean']) / stats['qpos_std']
            qpos = torch.from_numpy(qpos).float().cuda().unsqueeze(0)
            predictions = policy(qpos, get_image(timestep, camera_names))

        if decay is None:
            action = predictions[:, step % query_frequency]
        else:
            action = ensemble_action(history, predictions, step, chunk_size, first_allowed_step, decay)
        action = action.squeeze(0).cpu().numpy() * stats['action_std'] + stats['action_mean']
        timestep = env.step(action)
        rewards.append(int(timestep.reward))

        if step == args.teleport_step:
            timestep, pre_teleport_xyz = teleport_cube(env, timestep, target)
            if args.mode == 'reset':
                first_allowed_step = step + 1

    fields = ['frame'] + [
        f'{camera}_{field}'
        for camera in ('top', 'angle')
        for field in ('x', 'y', 'area', 'jump')
    ]
    detector_path = args.output_dir / f'detector_episode{episode:03d}.csv'

    with detector_path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(detector_rows)

    reset_path = args.output_dir / f'reset_episode{episode:03d}.json'
    reset_path.write_text(
        json.dumps({
            'mode': args.mode,
            'threshold_px': args.detector_threshold,
            'reset_steps': reset_events
        }, indent=2) + '\n'
    )

    if video_path is not None:
        from constants import DT
        from visualize_episodes import save_videos

        save_videos(frames, DT, video_path=str(video_path))
    return rewards, pre_teleport_xyz


def run(args):
    # Import the user's ACT code from the cluster checkout without editing it.
    for variable in ('CAM_DROPOUT', 'AUG', 'TEST_CORRUPT', 'BLACKOUT_T', 'BLACKOUT_LEN'):
        os.environ.pop(variable, None)
    args.code_dir = args.code_dir.resolve(strict=True)
    args.checkpoint_dir = args.checkpoint_dir.resolve(strict=True)
    sys.path.insert(0, str(args.code_dir))
    from constants import SIM_TASK_CONFIGS
    from sim_env import make_sim_env
    from utils import set_seed

    config = SIM_TASK_CONFIGS[TASK]
    steps = config['episode_len']
    if args.teleport_step is not None and not 0 <= args.teleport_step < steps - 1:
        raise ValueError('Teleport must leave at least one post-teleport action step.')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA device visible. Run inside a Slurm GPU allocation.')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    set_seed(1000)
    print(f'Torch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(0)}')
    policy, stats, chunk_size = load_policy(args, config['camera_names'])
    env = make_sim_env(TASK)
    max_reward = env.task.max_reward
    pose_plan = paired_pose_plan(args.rollouts, args.region, args.pose_seed, args.teleport_step is not None)
    metadata = {
        'mode': args.mode, 'decay': DECAYS[args.mode], 'region': args.region,
        'teleport_step': args.teleport_step, 'model_seed': args.model_seed,
        'pose_seed': args.pose_seed, 'rollouts': args.rollouts, 'max_reward': max_reward,
        'checkpoint': str(args.checkpoint_dir), 'code_dir': str(args.code_dir),
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
    }
    metadata['detector_threshold_px'] = (
        args.detector_threshold if args.mode == 'auto' else None
    )
    metadata['reset_source'] = (
        'two_view_visual' if args.mode == 'auto'
        else 'oracle' if args.mode == 'reset'
        else 'none'
    )
    (args.output_dir / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
    episode_results = []
    with (args.output_dir / 'episodes.jsonl').open('x', buffering=1) as output:
        for episode, (start, target) in enumerate(pose_plan):
            video_path = args.output_dir / f'video{episode}.mp4' if episode < args.videos else None
            rewards, old_xyz = rollout(env, policy, stats, chunk_size, steps, config['camera_names'],
                                       args, start, target, video_path, episode)
            post_rewards = rewards if target is None else rewards[args.teleport_step + 1:]
            result = {
                'episode': episode, 'start_xyz': start[:3].tolist(),
                'target_xyz': None if target is None else target[:3].tolist(),
                'pre_teleport_xyz': None if old_xyz is None else old_xyz.tolist(),
                'displacement_m': None if old_xyz is None else float(np.linalg.norm(target[:3] - old_xyz)),
                'highest_reward': max(rewards), 'return': sum(rewards),
                'success': max(rewards) == max_reward,
                'success_after_teleport': None if target is None else max(post_rewards) == max_reward,
            }
            output.write(json.dumps(result) + '\n')
            episode_results.append(result)
            print(f'Episode {episode + 1}/{args.rollouts}: reward={result["highest_reward"]} '
                  f'success={result["success"]}')
    successes = sum(item['success'] for item in episode_results)
    summary = {**metadata, 'successes': successes, 'success_rate': successes / args.rollouts,
               'average_return': float(np.mean([item['return'] for item in episode_results]))}
    if args.teleport_step is not None:
        summary['successes_after_teleport'] = sum(item['success_after_teleport'] for item in episode_results)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Success rate: {successes}/{args.rollouts} = {summary["success_rate"]:.1%}')


if __name__ == '__main__':
    run(parse_args())
