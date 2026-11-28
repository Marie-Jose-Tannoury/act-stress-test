#!/usr/bin/env python
"""Patch 07: camera dropout (training) + camera blackout (evaluation).

Controlled ONLY by environment variables, so all old commands behave exactly as before:
  CAM_DROPOUT=0.3     -> during training, each sample's camera image is set to black with prob 0.3
  BLACKOUT_T=100      -> during evaluation, camera image is black for steps
  BLACKOUT_LEN=100       BLACKOUT_T <= t < BLACKOUT_T + BLACKOUT_LEN

Safe: checks every anchor first, changes nothing if any check fails, keeps .bak07 backups,
and writes diffs to ~/act_logs/patches/07_camdrop_*.diff
"""
import os, re, sys, shutil, subprocess

ROOT = os.path.expanduser('~/act_exp')
PATCH_DIR = os.path.expanduser('~/act_logs/patches')
POLICY = os.path.join(ROOT, 'policy.py')
IMITATE = os.path.join(ROOT, 'imitate_episodes.py')
MARK = '[patch07]'

def die(msg):
    print('ERROR:', msg)
    print('Nothing was changed.')
    sys.exit(1)

pol = open(POLICY).read()
imi = open(IMITATE).read()

if MARK in pol or MARK in imi:
    die('patch07 already applied (marker found). Nothing to do.')

# ---------- policy.py: camera dropout inside ACTPolicy.__call__ ----------
i_cls = pol.find('class ACTPolicy')
if i_cls < 0:
    die('class ACTPolicy not found in policy.py')
anchor = '        image = normalize(image)\n'
i_anchor = pol.find(anchor, i_cls)
i_next_cls = pol.find('\nclass ', i_cls + 10)
if i_anchor < 0 or (i_next_cls > 0 and i_anchor > i_next_cls):
    die('"image = normalize(image)" not found inside ACTPolicy')

drop_code = (
    f'        # {MARK} camera dropout, training only (actions given). Black = zeros before normalization.\n'
    '        if actions is not None and CAM_DROPOUT > 0:\n'
    '            keep = (torch.rand(image.shape[0], *([1] * (image.dim() - 1)), device=image.device) > CAM_DROPOUT).to(image.dtype)\n'
    '            image = image * keep\n'
)
pol_new = pol[:i_anchor] + drop_code + pol[i_anchor:]
pol_header = (
    f'import os  # {MARK}\n'
    'import torch\n'
    "CAM_DROPOUT = float(os.environ.get('CAM_DROPOUT', '0'))\n"
    f"print(f'{MARK} CAM_DROPOUT={{CAM_DROPOUT}}', flush=True)\n"
)
pol_new = pol_header + pol_new

# ---------- imitate_episodes.py: camera blackout in eval loop ----------
m = re.search(r'^([ \t]*)curr_image = get_image\(ts, camera_names\)[ \t]*\n', imi, flags=re.M)
if not m:
    die('"curr_image = get_image(ts, camera_names)" not found in imitate_episodes.py')
if len(re.findall(r'^[ \t]*curr_image = get_image\(ts, camera_names\)', imi, flags=re.M)) != 1:
    die('"curr_image = get_image(...)" found more than once in imitate_episodes.py')
ind = m.group(1)
black_code = (
    f'{ind}if BLACKOUT_LEN > 0 and BLACKOUT_T <= t < BLACKOUT_T + BLACKOUT_LEN:  # {MARK}\n'
    f'{ind}    if t == BLACKOUT_T: print(f"BLACKOUT start t={{t}} len={{BLACKOUT_LEN}}", flush=True)\n'
    f'{ind}    curr_image = torch.zeros_like(curr_image)\n'
)
imi_new = imi[:m.end()] + black_code + imi[m.end():]
imi_header = (
    f'import os  # {MARK}\n'
    "BLACKOUT_T = int(os.environ.get('BLACKOUT_T', '-1'))\n"
    "BLACKOUT_LEN = int(os.environ.get('BLACKOUT_LEN', '0'))\n"
    f"if BLACKOUT_LEN > 0: print(f'{MARK} BLACKOUT_T={{BLACKOUT_T}} BLACKOUT_LEN={{BLACKOUT_LEN}}', flush=True)\n"
)
imi_new = imi_header + imi_new

# ---------- write (all checks passed) ----------
shutil.copy(POLICY, POLICY + '.bak07')
shutil.copy(IMITATE, IMITATE + '.bak07')
open(POLICY, 'w').write(pol_new)
open(IMITATE, 'w').write(imi_new)

os.makedirs(PATCH_DIR, exist_ok=True)
for f, name in [(POLICY, 'policy'), (IMITATE, 'imitate')]:
    out = os.path.join(PATCH_DIR, f'07_camdrop_{name}.diff')
    with open(out, 'w') as fh:
        subprocess.run(['diff', '-u', f + '.bak07', f], stdout=fh)
    print('diff saved:', out)

print('ALL PATCHES OK')
