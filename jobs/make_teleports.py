#!/usr/bin/env python
"""Read a recovery-demo generation log and write <dataset_dir>/teleports.json = {episode_id: teleport_step or null}.
Usage: python make_teleports.py <gen_log> <dataset_dir> <num_episodes>"""
import json, re, sys, os

log, dataset_dir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
tele, cur = {}, None
for line in open(log):
    m = re.match(r'^episode_idx=(\d+)\s*$', line)
    if m:
        cur = int(m.group(1))
        tele.setdefault(cur, None)
        continue
    m = re.search(r'RECOVERY demo: teleport at t=(\d+)', line)
    if m:
        assert cur is not None and tele[cur] is None, f'unexpected teleport line for episode {cur}'
        tele[cur] = int(m.group(1))
assert sorted(tele) == list(range(n)), f'expected episodes 0..{n-1}, found {len(tele)}'
out = os.path.join(dataset_dir, 'teleports.json')
json.dump({str(k): v for k, v in sorted(tele.items())}, open(out, 'w'), indent=0)
ts = [v for v in tele.values() if v is not None]
print(f'{len(ts)} / {n} episodes with a teleport (t from {min(ts)} to {max(ts)}) -> {out}')
