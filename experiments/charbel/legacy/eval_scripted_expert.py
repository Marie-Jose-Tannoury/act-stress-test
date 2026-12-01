"""Evaluate scripted expert on the ACT OOD cube positions."""
import argparse
import json
from pathlib import Path

from constants import (
    SIM_TASK_CONFIGS,
    PUPPET_GRIPPER_POSITION_NORMALIZE_FN,
)
import ee_sim_env
from ee_sim_env import make_ee_sim_env
from scripted_policy import PickAndTransferPolicy
from sim_env import make_sim_env, BOX_POSE
from study_protocol import paired_pose_plan

TASK = "sim_transfer_cube_scripted"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True,
                   choices=["x-low-near", "x-high-near"])
    p.add_argument("--rollouts", required=True, type=int)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()

    if args.rollouts < 1:
        p.error("rollouts must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=False)

    steps = SIM_TASK_CONFIGS[TASK]["episode_len"]
    poses = paired_pose_plan(args.rollouts, args.region, 1000, False)

    ee_env = make_ee_sim_env(TASK)
    joint_env = make_sim_env(TASK)
    results = []

    with (args.output_dir / "episodes.jsonl").open("x", buffering=1) as f:
        for i, (start, _) in enumerate(poses):

            # Same cube position as ACT's corresponding episode.
            ee_sim_env.sample_box_pose = lambda start=start: start.copy()

            ts = ee_env.reset()
            observations = [ts]
            expert = PickAndTransferPolicy(inject_noise=False)

            # 1. Execute the expert in end-effector space.
            for _ in range(steps):
                ts = ee_env.step(expert(ts))
                observations.append(ts)

            ee_reward = max(int(t.reward) for t in observations[1:])

            # 2. Convert the demonstrated trajectory to joint actions.
            actions = []
            for t in observations[:-1]:
                a = t.observation["qpos"].copy()
                ctrl = t.observation["gripper_ctrl"]
                a[6] = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[0])
                a[13] = PUPPET_GRIPPER_POSITION_NORMALIZE_FN(ctrl[2])
                actions.append(a)

            # 3. Replay in ACT's joint-controlled simulator.
            BOX_POSE[0] = start.copy()
            ts = joint_env.reset()
            rewards = []

            for action in actions:
                ts = joint_env.step(action)
                rewards.append(int(ts.reward))

            joint_reward = max(rewards)

            result = {
                "episode": i,
                "start_xyz": start[:3].tolist(),
                "ee_max_reward": ee_reward,
                "joint_max_reward": joint_reward,
                "ee_success": ee_reward == 4,
                "joint_success": joint_reward == 4,
            }

            f.write(json.dumps(result) + "\n")
            results.append(result)

            print(
                f"Episode {i+1}/{args.rollouts}: "
                f"EE={ee_reward}/4, joint={joint_reward}/4",
                flush=True,
            )

    summary = {
        "region": args.region,
        "pose_seed": 1000,
        "rollouts": args.rollouts,
        "ee_successes": sum(r["ee_success"] for r in results),
        "joint_successes": sum(r["joint_success"] for r in results),
    }

    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("SUMMARY:", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
