#!/usr/bin/env python
"""Patch 12: masked recovery training (utils.py, EpisodicDataset). Active only with RECOVERY_MASK=1."""
import os, sys, shutil, subprocess

P = os.path.expanduser('~/act_exp/utils.py')
MARK = '[patch12]'
s = open(P).read()
if MARK in s:
    sys.exit('ERROR: patch12 already applied. Nothing changed.')

a1 = "        self.is_sim = None\n        self.__getitem__(0) # initialize self.is_sim\n"
b1 = ("        self.is_sim = None\n"
      f"        self.teleports = None  # {MARK}\n"
      "        if os.environ.get('RECOVERY_MASK') == '1':\n"
      "            import json\n"
      "            _tp = os.path.join(dataset_dir, 'teleports.json')\n"
      "            assert os.path.exists(_tp), f'RECOVERY_MASK=1 but {_tp} is missing'\n"
      "            self.teleports = {int(k): v for k, v in json.load(open(_tp)).items()}\n"
      "            _n = sum(self.teleports.get(int(e)) is not None for e in episode_ids)\n"
      f"            print(f'{MARK} RECOVERY_MASK on: {{_n}} / {{len(episode_ids)}} episodes in this split have a teleport', flush=True)\n"
      "        self.__getitem__(0) # initialize self.is_sim\n")
a2 = "        is_pad[action_len:] = 1\n"
b2 = ("        is_pad[action_len:] = 1\n"
      f"        if self.teleports is not None:  # {MARK} hide post-teleport actions the image cannot predict\n"
      "            T = self.teleports.get(int(episode_id))\n"
      "            if T is not None and start_ts <= T + 1:\n"
      "                is_pad[T + 1 - start_ts:] = 1\n")
for a in (a1, a2):
    if s.count(a) != 1:
        sys.exit(f'ERROR: anchor not found exactly once: {a!r}. Nothing changed.')
s = s.replace(a1, b1).replace(a2, b2)

shutil.copy(P, P + '.bak12')
open(P, 'w').write(s)
os.makedirs(os.path.expanduser('~/act_logs/patches'), exist_ok=True)
out = os.path.expanduser('~/act_logs/patches/12_recovery_mask.diff')
with open(out, 'w') as fh:
    subprocess.run(['diff', '-u', P + '.bak12', P], stdout=fh)
print('diff saved:', out)
print('PATCH12 OK')
