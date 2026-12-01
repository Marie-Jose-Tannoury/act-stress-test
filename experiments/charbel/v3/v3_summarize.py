"""Validate and summarize all version-3 horizontal-only ACT recovery results."""

import argparse
import csv
import json
import numpy as np
from collections import defaultdict
from pathlib import Path


GROUPS = {
    'heldout': {
        ('clean', 'original'): 50, ('clean', 'auto'): 50,
        ('fixed', 'original'): 50, ('fixed', 'newer'): 50,
        ('fixed', 'auto'): 50, ('fixed', 'reset'): 50,
    },
    'calibration': {('clean', 'auto'): 10, ('fixed', 'auto'): 10},
    'magnitude': {(v, m): 10 for v in ('02cm', '05cm', '10cm')
                  for m in ('original', 'auto', 'reset')},
    'timing': {(v, m): 10 for v in ('early', 'middle', 'late')
               for m in ('original', 'auto', 'reset')},
}


def load_group(root, study, group):
    run_dir = root / study
    assert run_dir.exists(), f'Missing study: {run_dir}'
    run_items = defaultdict(list)
    observed = set()
    for config_path in sorted(run_dir.glob('*/config.json')):
        folder = config_path.parent
        cfg = json.loads(config_path.read_text())
        if cfg.get('protocol_version') != 'v3_horizontal_20261128':
            raise AssertionError(f'Wrong protocol version: {config_path}')
        expected_pose = {'heldout': 3000, 'calibration': 2000,
                         'magnitude': 6100, 'timing': 4100}[study]
        if cfg.get('pose_seed') != expected_pose:
            raise AssertionError(f'Unexpected pose seed in {config_path}: {cfg.get("pose_seed")}')
        if cfg.get('detector_threshold_px') != 12:
            raise AssertionError(f'Detector threshold changed in {config_path}')
        if study == 'timing' and cfg.get('schedule_seed') != 7100:
            raise AssertionError(f'Timing schedule changed in {config_path}')
        episodes_path = folder / 'episodes.jsonl'
        if not (folder / 'summary.json').is_file():
            raise AssertionError(f'Incomplete run: {folder}')
        if not episodes_path.is_file():
            raise AssertionError(f'Missing episodes: {folder}')
        episodes = [json.loads(s) for s in episodes_path.read_text().splitlines() if s]
        label = (folder.name.split('_')[0])
        key = (label, cfg['mode'], cfg['model_seed'])
        if key in observed:
            raise AssertionError(f'Duplicate run for {key} in {study}: {folder}')
        observed.add(key)
        wanted = group.get((label, cfg['mode']))
        if wanted is None or cfg['model_seed'] not in (0, 1, 2):
            raise AssertionError(f'Unexpected run: {folder}')
        if len(episodes) != wanted or cfg['rollouts'] != wanted:
            raise AssertionError(f'Wrong number of episodes: {folder} {len(episodes)}/{wanted}')
        for i, e in enumerate(episodes):
            if e['episode'] != i:
                raise AssertionError(f'Out-of-order episodes in {folder}')
            if label == 'clean':
                assert e['teleport_step'] is None
                assert e['success_after_teleport'] is None
            else:
                assert e['teleport_step'] is not None
                assert abs(e['displacement_z_m']) < 1e-9, (folder, i, e)
                if study in ('magnitude', 'timing'):
                    assert abs(e['displacement_xy_m'] - e['nominal_offset_m']) < 1e-6
            run_items[(label, cfg['mode'])].append(e)
    missing = []
    for (label, mode), count in group.items():
        for seed in range(3):
            if (label, mode, seed) not in observed:
                missing.append((label, mode, seed))
    if missing:
        raise AssertionError(f'INCOMPLETE {study}: missing {missing}')
    expected_runs = len(group) * 3
    assert len(observed) == expected_runs, (study, len(observed), expected_runs)
    return run_items, len(observed)


def validate_pairing(study, rows):
    """Assert paired initial poses and fixed intervention plans across methods."""
    if study in ('heldout', 'calibration'):
        labels = ('fixed',)
    elif study == 'magnitude':
        labels = ('02cm', '05cm', '10cm')
    else:
        labels = ('early', 'middle', 'late')
    for label in labels:
        original_mode = 'original' if (label, 'original') in rows else 'auto'
        reference = {(e['model_seed'], e['episode']): e for e in rows[(label, original_mode)]}
        for (label2, mode), current in rows.items():
            if label2 != label:
                continue
            for e in current:
                anchor = reference[e['model_seed'], e['episode']]
                for field in ('start_xyz', 'planned_xy', 'teleport_step'):
                    same = (np.allclose(e[field], anchor[field], rtol=0, atol=1e-12)
                            if field == 'planned_xy' else e[field] == anchor[field])
                    if not same:
                        raise AssertionError(f'Unpaired {field}: {study} {label} {mode} episode {e["episode"]}')
    if study in ('heldout', 'calibration'):
        # Clean and disturbed cases must be paired on identical initial cube poses.
        clean = {(e['model_seed'],e['episode']):e for e in rows[('clean','auto')]}
        for label in ('fixed',):
            for mode in ('original','newer','auto','reset') if study=='heldout' else ('auto',):
                for e in rows[(label,mode)]:
                    if e['start_xyz'] != clean[e['model_seed'],e['episode']]['start_xyz']:
                        raise AssertionError(f'Unpaired clean/fixed cube starts: {study} {mode}')
    if study == 'magnitude':
        for label in ('05cm', '10cm'):
            for mode in ('original','auto','reset'):
                base = {(e['model_seed'],e['episode']):e for e in rows[('02cm',mode)]}
                for e in rows[(label,mode)]:
                    orig = base[e['model_seed'],e['episode']]
                    for field in ('start_xyz', 'teleport_step'):
                        same = (np.allclose(e[field], orig[field], rtol=0, atol=1e-12)
                                if field == 'planned_xy' else e[field] == orig[field])
                        if not same:
                            raise AssertionError(f'Magnitude pairing error: {field}')
                    # planned_xy is a unit vector for all magnitudes.
                    if not np.allclose(e['planned_xy'], orig['planned_xy'], rtol=0, atol=1e-12):
                        raise AssertionError('Magnitude directions not matched')
    if study == 'timing':
        for label in ('middle', 'late'):
            for mode in ('original','auto','reset'):
                base = {(e['model_seed'],e['episode']):e for e in rows[('early',mode)]}
                for e in rows[(label,mode)]:
                    orig=base[e['model_seed'],e['episode']]
                    for field in ('start_xyz','planned_xy'):
                        same = (np.allclose(e[field], orig[field], rtol=0, atol=1e-12)
                                if field == 'planned_xy' else e[field] == orig[field])
                        if not same:
                            raise AssertionError(f'Timing pairing error: {field}')


def counts(rows, label, mode):
    eps = rows[(label,mode)]
    n = len(eps)
    success = sum(e['success'] if label=='clean' else e['success_after_teleport'] for e in eps)
    triggers = sum(bool(e['reset_steps']) for e in eps) if mode=='auto' else None
    timely = sum(e['teleport_step'] is not None and (e['teleport_step']+1) in e['reset_steps'] for e in eps) if mode=='auto' else None
    extra = sum(any((e['teleport_step'] is None or step!=e['teleport_step']+1) for step in e['reset_steps']) for e in eps) if mode=='auto' else None
    before = sum(bool(e['completed_before_teleport']) for e in eps)
    outside = sum(e.get('target_in_spawn_xy_region') is False for e in eps)
    dist = [e['displacement_xy_m'] for e in eps if e['teleport_step'] is not None]
    return {
        'condition':label, 'method':mode, 'episodes':n, 'successes':success,
        'success_pct':round(100*success/n,2),
        'auto_triggers':triggers, 'timely_detection':timely,
        'episodes_with_extra_resets':extra,
        'completed_before_teleport':before,
        'target_outside_spawn_xy':outside,
        'mean_xy_displacement_m':round(sum(dist)/len(dist),5) if dist else None,
    }


def paired_differences(rows, label, mode, reference_mode='original'):
    if (label,reference_mode) not in rows or (label,mode) not in rows:
        return None
    base={(e['model_seed'],e['episode']):e for e in rows[(label,reference_mode)]}
    recovered=regressed=0
    for e in rows[(label,mode)]:
        other=base[e['model_seed'],e['episode']]
        now=e['success_after_teleport']
        was=other['success_after_teleport']
        recovered+=bool(now and not was)
        regressed+=bool(was and not now)
    return f'+{recovered}/-{regressed}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--root',type=Path,default=Path('outputs/results/v3_horizontal'))
    args=p.parse_args()
    root=args.root/args.tag
    if not root.is_dir():
        p.error(f'Missing results: {root}')
    all_summaries=[]
    total_runs=0
    total_eps=0
    for study, group in GROUPS.items():
        rows,nruns=load_group(root,study,group)
        validate_pairing(study,rows)
        total_runs+=nruns
        print(f'\n=== {study.upper()} ({nruns} complete runs) ===')
        for label,mode in group:
            out=counts(rows,label,mode)
            if mode=='auto' and label!='clean':
                out['auto_vs_original']=paired_differences(rows,label,'auto')
                out['auto_vs_oracle']=paired_differences(rows,label,'auto','reset')
            all_summaries.append({'study':study,**out})
            total_eps+=out['episodes']
            print(f"{label:>7} {mode:>8} {out['successes']:>3}/{out['episodes']:<3} "
                  f"({out['success_pct']:>5.1f}%)  "
                  f"auto_on_time={out['timely_detection']}  "
                  f"extra_reset={out['episodes_with_extra_resets']} "
                  f"precompleted={out['completed_before_teleport']} "
                  f"outside={out['target_outside_spawn_xy']} "
                  f"auto_vs_original={out.get('auto_vs_original')}")
    assert total_eps==1500, total_eps
    assert total_runs==78, total_runs
    csv_file=root/'v3_all_results.csv'
    with csv_file.open('w',newline='') as f:
        keys=list(dict.fromkeys(k for row in all_summaries for k in row))
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader(); writer.writerows(all_summaries)
    (root/'v3_all_results.json').write_text(json.dumps({
        'tag':args.tag,'complete_runs':total_runs,'total_episodes':total_eps,
        'summary':all_summaries},indent=2)+'\n')
    print(f'\nALL CHECKS PASSED: {total_runs} configurations, {total_eps} rollouts')
    print(f'CSV: {csv_file}\nJSON: {root / "v3_all_results.json"}')

if __name__=='__main__':
    main()
