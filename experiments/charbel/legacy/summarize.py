"""Summarize complete ACT study runs and paired success differences."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def load_runs(root, pose_seed):
    runs = {}
    incomplete = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or directory.name.startswith('smoke_'):
            continue
        summary_file = directory / 'summary.json'
        if not summary_file.is_file():
            incomplete.append(directory.name)
            continue
        summary = json.loads(summary_file.read_text())
        if summary['pose_seed'] != pose_seed:
            continue
        key = (summary['region'], summary['teleport_step'], summary['mode'], summary['model_seed'])
        episodes = [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]
        if len(episodes) != summary['rollouts']:
            raise ValueError(f'Unexpected number of episodes in {directory}.')
        if key in runs:
            print(f'Skipping duplicate run: {directory.name} (condition: {key})')
            continue
        runs[key] = (summary, episodes)
    for name in incomplete:
        print(f'Incomplete run: {name}')
    return runs


def paired_difference(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError('Run lengths differ.')
    gains = losses = 0
    for before, after in zip(reference, candidate):
        if before['episode'] != after['episode'] or before['target_xyz'] != after['target_xyz']:
            raise ValueError('Episode IDs or teleport targets differ.')
        if before['start_xyz'] != after['start_xyz']:
            raise ValueError('Starting positions differ.')
        gains += after['success_after_teleport'] and not before['success_after_teleport']
        losses += before['success_after_teleport'] and not after['success_after_teleport']
    return gains, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--pose-seed', type=int, default=1000)
    args = parser.parse_args()
    runs = load_runs(args.results_root, args.pose_seed)
    groups = defaultdict(list)
    for (region, step, mode, seed), (summary, episodes) in runs.items():
        groups[(region, step, mode)].append((seed, summary, episodes))

    print('region          scenario  mode          count by checkpoint seed         mean ± sample SD')
    for (region, step, mode), entries in sorted(groups.items(), key=lambda item: str(item[0])):
        moved = step is not None
        field = 'successes_after_teleport' if moved else 'successes'
        counts = ', '.join(f'{seed}: {summary[field]}/{summary["rollouts"]}'
                           for seed, summary, _ in sorted(entries))
        rates = [100 * summary[field] / summary['rollouts'] for _, summary, _ in entries]
        sd = f'{statistics.stdev(rates):.1f}' if len(rates) > 1 else 'n/a'
        scenario = f't={step}' if moved else 'clean'
        print(f'{region:15} {scenario:9} {mode:13} {counts:32} {statistics.mean(rates):.1f}% ± {sd} pp')

    print('\nPaired moved-cube comparisons against original temporal ensemble')
    for (region, step, mode, seed), (summary, episodes) in sorted(runs.items(), key=lambda item: str(item[0])):
        if step is None or mode == 'original':
            continue
        reference = runs.get((region, step, 'original', seed))
        if reference is None:
            continue
        gains, losses = paired_difference(reference[1], episodes)
        delta = 100 * (gains - losses) / summary['rollouts']
        print(f'{mode:13} seed {seed}: {gains} recovered, {losses} regressed, {delta:+.1f} pp')


if __name__ == '__main__':
    main()
