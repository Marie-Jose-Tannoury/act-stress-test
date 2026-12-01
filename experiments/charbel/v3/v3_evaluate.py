"""Versioned, horizontal-only ACT recovery experiment; never edits the ACT checkout.

Four studies: clean, fixed (original held-out XY destinations), magnitude,
randomized timing. All disturbed studies retain current cube height and pose
quaternion at teleportation, while zeroing cube velocity as in the original
protocol. An instantaneous object relocation is an artificial intervention.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from v3_study_protocol import X_RANGES, ensemble_action, paired_pose_plan
from v3_visual_detector import locate_cube

TASK = 'sim_transfer_cube_scripted'
DECAYS = {'original': 0.01, 'newer': -0.01, 'auto': 0.01, 'reset': 0.01}
WINDOWS = {'early': (20, 50), 'middle': (90, 130), 'late': (180, 240)}
TOL = 1e-6


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', required=True, choices=('clean', 'fixed', 'magnitude', 'timing'))
    p.add_argument('--mode', required=True, choices=DECAYS)
    p.add_argument('--model-seed', required=True, type=int)
    p.add_argument('--pose-seed', required=True, type=int)
    p.add_argument('--rollouts', required=True, type=int)
    p.add_argument('--code-dir', required=True, type=Path)
    p.add_argument('--checkpoint-dir', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--magnitude-m', type=float, choices=(0.02, 0.05, 0.10))
    p.add_argument('--timing-window', choices=tuple(WINDOWS))
    p.add_argument('--schedule-seed', type=int, default=7100)
    p.add_argument('--detector-threshold', type=float, default=12.0)
    p.add_argument('--videos', type=int, default=0)
    args = p.parse_args(argv)
    if args.rollouts < 1 or not 0 <= args.videos <= args.rollouts:
        p.error('Invalid rollout/video count')
    if not 0 <= args.pose_seed < 2**32:
        p.error('Pose seed must be uint32')
    if args.detector_threshold <= 0:
        p.error('Detector threshold must be positive')
    if args.study == 'magnitude' and args.magnitude_m is None:
        p.error('Magnitude study requires --magnitude-m')
    if args.study != 'magnitude' and args.magnitude_m is not None:
        p.error('--magnitude-m is only for magnitude study')
    if args.study == 'timing' and args.timing_window is None:
        p.error('Timing study requires --timing-window')
    if args.study != 'timing' and args.timing_window is not None:
        p.error('--timing-window is only for timing study')
    if args.study == 'clean' and args.mode not in ('original', 'auto'):
        p.error('Clean controls must use original or auto, as in original held-out')
    return args


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def planned_directions(n, pose_seed):
    """For each episode, select a unit direction valid for a 10 cm shift at start.

    This is *matched across magnitudes/methods/windows*, not guaranteed to
    remain in the spawn bounds after the robot later moves the cube.
    """
    starts = paired_pose_plan(n, 'id', pose_seed, False)
    rng = np.random.RandomState(pose_seed ^ 0x53B71942)
    plan = []
    for start, _ in starts:
        for _attempt in range(100000):
            theta = rng.uniform(-np.pi, np.pi)
            unit = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
            endpoint = start[:2] + 0.10 * unit
            if 0.0 <= endpoint[0] <= 0.20 and 0.4 <= endpoint[1] <= 0.6:
                plan.append((start, unit))
                break
        else:
            raise RuntimeError(f'No valid 10-cm direction for start {start[:2]}')
    return plan


def build_plan(study, n, pose_seed, magnitude_m=None, timing_window=None, schedule_seed=7100):
    if study == 'clean':
        return [(start, None, None, None) for start, _ in paired_pose_plan(n, 'id', pose_seed, False)]
    if study == 'fixed':
        return [(start, target[:2].copy(), 40, None)
                for start, target in paired_pose_plan(n, 'id', pose_seed, True)]
    pairs = planned_directions(n, pose_seed)
    if study == 'magnitude':
        return [(start, unit, 40, magnitude_m) for start, unit in pairs]
    low, high = WINDOWS[timing_window]
    rng = np.random.RandomState(schedule_seed)
    times = rng.randint(low, high + 1, size=n)
    return [(start, unit, int(t), 0.10) for (start, unit), t in zip(pairs, times)]


def desired_target(current_pose, study, destination_xy, offset_m):
    """Calculate intervention from instantaneous cube pose, preserving Z/quat."""
    actual = np.asarray(current_pose, dtype=np.float64).copy()
    if study == 'fixed':
        actual[:2] = destination_xy
    elif study in ('magnitude', 'timing'):
        actual[:2] += offset_m * destination_xy
    else:
        raise ValueError(f'Cannot teleport in {study}')
    return actual


def validate_teleport(before, after, study, destination_xy, offset_m):
    delta = after[:3] - before[:3]
    z = abs(delta[2])
    if z > 1e-9:
        raise AssertionError(f'NONZERO VERTICAL DISPLACEMENT: {delta}')
    if not np.allclose(before[3:7], after[3:7], atol=1e-12, rtol=0):
        raise AssertionError('Cube orientation changed during teleport')
    if study == 'fixed':
        if not np.allclose(after[:2], destination_xy, atol=1e-9, rtol=0):
            raise AssertionError('Fixed XY target does not match old held-out XY target')
    else:
        if abs(np.linalg.norm(delta[:2]) - offset_m) > TOL:
            raise AssertionError(f'Displacement {np.linalg.norm(delta[:2])} differs from {offset_m}')
    return delta


def contacts_at_event(physics):
    names = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        a = physics.model.id2name(c.geom1, 'geom')
        b = physics.model.id2name(c.geom2, 'geom')
        if a == 'red_box':
            names.add(str(b))
        if b == 'red_box':
            names.add(str(a))
    return sorted(names)


def policy_loader(args, camera_names):
    from imitate_episodes import make_policy
    config = {
        'lr': 1e-5, 'num_queries': 100, 'kl_weight': 10, 'hidden_dim': 512,
        'dim_feedforward': 3200, 'lr_backbone': 1e-5, 'backbone': 'resnet18',
        'enc_layers': 4, 'dec_layers': 7, 'nheads': 8, 'camera_names': camera_names,
        'use_last_dec_layer': False, 'no_cvae': False, 'input_mode': 'full',
    }
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], '--eval', '--task_name', TASK, '--policy_class', 'ACT',
                    '--ckpt_dir', str(args.checkpoint_dir), '--seed', str(args.model_seed),
                    '--num_epochs', '2000', '--batch_size', '8']
        policy = make_policy('ACT', config)
    finally:
        sys.argv = original_argv
    policy.load_state_dict(torch.load(args.checkpoint_dir / 'policy_best.ckpt', map_location='cpu'))
    policy.cuda().eval()
    with (args.checkpoint_dir / 'dataset_stats.pkl').open('rb') as f:
        stats = pickle.load(f)
    return policy, stats, config['num_queries']


@torch.inference_mode()
def rollout(env, policy, stats, chunk_size, steps, camera_names, args, start,
            destination_xy, event_step, offset_m, episode, max_reward):
    from imitate_episodes import get_image
    from sim_env import BOX_POSE

    BOX_POSE[0] = start.copy()
    timestep = env.reset()
    history = torch.zeros((steps, steps + chunk_size, 14), device='cuda')
    first_allowed_step = 0
    rewards = []
    previous = {'top': None, 'angle': None}
    csv_rows = []
    resets = []
    videos = []
    event_info = None

    for step in range(steps):
        row = {'frame': step}
        for camera in ('top', 'angle'):
            point = locate_cube(timestep.observation['images'][camera])
            prev = previous[camera]
            jump = None if point is None or prev is None else float(
                np.hypot(point[0] - prev[0], point[1] - prev[1]))
            row[f'{camera}_x'] = '' if point is None else point[0]
            row[f'{camera}_y'] = '' if point is None else point[1]
            row[f'{camera}_area'] = '' if point is None else point[2]
            row[f'{camera}_jump'] = '' if jump is None else jump
            previous[camera] = point
        csv_rows.append(row)

        if args.mode == 'auto':
            jumps = [row['top_jump'], row['angle_jump']]
            if all(j != '' and j > args.detector_threshold for j in jumps):
                first_allowed_step = step
                resets.append(step)
                print(f'AUTO_RESET episode={episode} step={step} '
                      f'top={jumps[0]:.2f}px angle={jumps[1]:.2f}px', flush=True)

        if episode < args.videos:
            videos.append(timestep.observation['images'])
        normalized = (timestep.observation['qpos'] - stats['qpos_mean']) / stats['qpos_std']
        qpos = torch.from_numpy(normalized).float().cuda().unsqueeze(0)
        predictions = policy(qpos, get_image(timestep, camera_names))
        action = ensemble_action(history, predictions, step, chunk_size, first_allowed_step, DECAYS[args.mode])
        action = action.squeeze(0).cpu().numpy() * stats['action_std'] + stats['action_mean']
        timestep = env.step(action)
        rewards.append(int(timestep.reward))

        if event_step is not None and step == event_step:
            physics = env.physics
            if physics.data.qpos.size != 23:
                raise RuntimeError('Unexpected cube state size; simulator changed')
            pre_pose = physics.data.qpos[-7:].copy()
            pre_velocity = physics.data.qvel[-6:].copy()
            pre_contacts = contacts_at_event(physics)
            new_pose = desired_target(pre_pose, args.study, destination_xy, offset_m)
            delta = validate_teleport(pre_pose, new_pose, args.study, destination_xy, offset_m)
            physics.data.qpos[-7:] = new_pose
            physics.data.qvel[-6:] = 0  # Matches original intervention's velocity reset.
            physics.forward()
            timestep = timestep._replace(observation=env.task.get_observation(physics))
            if args.mode == 'reset':
                first_allowed_step = step + 1
            x, y = new_pose[:2]
            event_info = {
                'pre_teleport_pose': pre_pose.tolist(),
                'realized_target_pose': new_pose.tolist(),
                'pre_teleport_velocity': pre_velocity.tolist(),
                'pre_teleport_contacts': pre_contacts,
                'reward_at_teleport': rewards[-1],
                'displacement_xy_m': float(np.linalg.norm(delta[:2])),
                'displacement_z_m': float(delta[2]),
                'displacement_3d_m': float(np.linalg.norm(delta)),
                'target_in_spawn_xy_region': bool(0 <= x <= 0.20 and 0.4 <= y <= 0.6),
            }

    output = args.output_dir
    fields = ['frame'] + [f'{cam}_{field}' for cam in ('top', 'angle')
                            for field in ('x', 'y', 'area', 'jump')]
    with (output / f'detector_episode{episode:03d}.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    (output / f'reset_episode{episode:03d}.json').write_text(
        json.dumps({'mode': args.mode, 'threshold_px': args.detector_threshold,
                    'reset_steps': resets}, indent=2) + '\n')
    if episode < args.videos:
        from constants import DT
        from visualize_episodes import save_videos
        save_videos(videos, DT, video_path=str(output / f'video{episode}.mp4'))

    before = rewards if event_step is None else rewards[:event_step + 1]
    after = None if event_step is None else rewards[event_step + 1:]
    result = {
        'episode': episode, 'mode': args.mode, 'study': args.study,
        'model_seed': args.model_seed, 'teleport_step': event_step,
        'start_xyz': start[:3].tolist(),
        'planned_xy': None if destination_xy is None else destination_xy.tolist(),
        'nominal_offset_m': offset_m,
        'reset_steps': resets,
        'success': max(rewards) == max_reward,
        'success_after_teleport': None if after is None else max(after) == max_reward,
        'completed_before_teleport': None if event_step is None else max(before) == max_reward,
        'highest_reward': max(rewards),
        'highest_reward_before_teleport': max(before),
        'highest_reward_after_teleport': None if after is None else max(after),
        'return': int(sum(rewards)),
    }
    if event_step is not None:
        if event_info is None:
            raise AssertionError('Event not actually applied')
        result.update(event_info)
    return result


def run(args):
    for name in ('CAM_DROPOUT', 'AUG', 'TEST_CORRUPT', 'BLACKOUT_T', 'BLACKOUT_LEN'):
        os.environ.pop(name, None)
    args.code_dir = args.code_dir.resolve(strict=True)
    args.checkpoint_dir = args.checkpoint_dir.resolve(strict=True)
    sys.path.insert(0, str(args.code_dir))
    from constants import SIM_TASK_CONFIGS
    from sim_env import make_sim_env
    from utils import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('Run under Slurm GPU allocation')
    steps = SIM_TASK_CONFIGS[TASK]['episode_len']
    if steps != 400:
        raise RuntimeError(f'Expected 400-step ACT task, got {steps}')
    if args.output_dir.exists():
        raise FileExistsError(f'Output already exists; refusing to overwrite: {args.output_dir}')
    args.output_dir.mkdir(parents=True)
    set_seed(1000)
    policy, stats, chunk_size = policy_loader(args, SIM_TASK_CONFIGS[TASK]['camera_names'])
    env = make_sim_env(TASK)
    plan = build_plan(args.study, args.rollouts, args.pose_seed, args.magnitude_m,
                      args.timing_window, args.schedule_seed)
    config = {
        'protocol_version': 'v3_horizontal_20261128',
        'study': args.study, 'mode': args.mode, 'model_seed': args.model_seed,
        'pose_seed': args.pose_seed, 'rollouts': args.rollouts,
        'magnitude_m': args.magnitude_m, 'timing_window': args.timing_window,
        'schedule_seed': args.schedule_seed, 'teleport_step_fixed': 40 if args.study in ('fixed', 'magnitude') else None,
        'detector_threshold_px': args.detector_threshold, 'camera_names': SIM_TASK_CONFIGS[TASK]['camera_names'],
        'detector_views': ['top', 'angle'],
        'checkpoint': str(args.checkpoint_dir), 'gpu': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'evaluator_sha256': sha(__file__),
        'study_protocol_sha256': sha(Path(__file__).with_name('v3_study_protocol.py')),
        'visual_detector_sha256': sha(Path(__file__).with_name('v3_visual_detector.py')),
        'teleport_geometry': 'current_z_and_quaternion_preserved; original_fixed_xy_destinations; 2D_magnitude_exact',
        'teleport_velocity': 'cube_qvel_zeroed',
        'primary_metric': 'max_reward_after_teleport' if args.study != 'clean' else 'max_reward_over_episode',
        'videos': args.videos,
    }
    (args.output_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    results = []
    with (args.output_dir / 'episodes.jsonl').open('x', buffering=1) as f:
        for episode, (start, destination_xy, step, offset) in enumerate(plan):
            result = rollout(env, policy, stats, chunk_size, steps, SIM_TASK_CONFIGS[TASK]['camera_names'],
                             args, start, destination_xy, step, offset, episode, env.task.max_reward)
            f.write(json.dumps(result) + '\n')
            results.append(result)
            print(f'EPISODE {episode + 1}/{args.rollouts} success={result["success"]}'
                  f' post={result["success_after_teleport"]}', flush=True)
    summary = {
        **config, 'successes': sum(r['success'] for r in results),
        'success_rate': sum(r['success'] for r in results) / len(results),
        'post_successes': sum(r['success_after_teleport'] for r in results if r['success_after_teleport'] is not None),
        'completed_before_teleport': sum(r['completed_before_teleport'] for r in results if r['completed_before_teleport'] is not None),
        'auto_triggers': sum(bool(r['reset_steps']) for r in results) if args.mode == 'auto' else None,
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'RUN COMPLETE {args.study} {args.mode} {summary["successes"]}/{len(results)}')


if __name__ == '__main__':
    run(parse_args())
