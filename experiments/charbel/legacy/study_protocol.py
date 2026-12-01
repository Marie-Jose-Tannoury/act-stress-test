"""Pose generation and temporal ensembling for the ACT cube-transfer study."""

import numpy as np
import torch


X_RANGES = {
    'id': (0.0, 0.20),
    'x-low-near': (-0.05, 0.0),
    'x-high-near': (0.20, 0.25),
    'x-low-far': (-0.10, -0.05),
    'x-high-far': (0.25, 0.30),
}


def cube_pose(rng, region='id'):
    x_min, x_max = X_RANGES[region]
    position = rng.uniform([x_min, 0.40, 0.05], [x_max, 0.60, 0.05])
    return np.concatenate((position, [1.0, 0.0, 0.0, 0.0]))


def paired_pose_plan(count, region, seed, teleport):
    """Sample starts and destinations on separate, policy-independent streams."""
    starts_rng = np.random.RandomState(seed)
    targets_rng = np.random.RandomState(seed ^ 0x9E3779B9)
    starts = [cube_pose(starts_rng, region) for _ in range(count)]
    targets = []
    for start in starts:
        target = None
        if teleport:
            target = cube_pose(targets_rng)
            while np.linalg.norm(target[:3] - start[:3]) < 0.05:
                target = cube_pose(targets_rng)
        targets.append(target)
    return list(zip(starts, targets))


def ensemble_action(buffer, predictions, step, chunk_size, first_allowed_step, decay):
    """Average actions for this step in oldest-to-newest order."""
    buffer[step, step:step + chunk_size] = predictions[0]
    first_step = max(first_allowed_step, step - chunk_size + 1)
    candidates = buffer[first_step:step + 1, step]

    # Preserve the reference evaluator's populated-row rule for comparable results.
    candidates = candidates[(candidates != 0).all(dim=1)]
    if len(candidates) == 0:
        return predictions[:, 0]

    logits = -decay * np.arange(len(candidates), dtype=np.float64)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    weights = candidates.new_tensor(weights, dtype=torch.float64)[:, None]
    return (candidates * weights).sum(dim=0, keepdim=True)
