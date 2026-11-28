#!/usr/bin/env python
"""Patch 08: image augmentation (training) + image corruptions (evaluation).
Requires patch07. Controlled ONLY by environment variables (old commands unchanged):

  AUG=shift          random shift: pad 24 px (replicate) + random crop back, per sample
  AUG=color          color jitter per sample: brightness/contrast/saturation x U(0.7,1.3),
                     per-channel gain x U(0.9,1.1)
  AUG=shift,color    both
  TEST_CORRUPT=dark  (eval only) image x 0.6
  TEST_CORRUPT=tint  (eval only) RGB x (1.25, 1.0, 0.75)
  TEST_CORRUPT=shift (eval only) camera shifted by 20 px
  TEST_CORRUPT=noise (eval only) + Gaussian noise, std 0.05

Augmentation only when actions are given (training/validation); corruption only at test time.
"""
import os, sys, shutil, subprocess

ROOT = os.path.expanduser('~/act_exp')
PATCH_DIR = os.path.expanduser('~/act_logs/patches')
POLICY = os.path.join(ROOT, 'policy.py')
MARK = '[patch08]'

def die(msg):
    print('ERROR:', msg); print('Nothing was changed.'); sys.exit(1)

pol = open(POLICY).read()
if MARK in pol:
    die('patch08 already applied.')
if '[patch07]' not in pol:
    die('apply patch07 first (python ~/act_jobs/patch07_camdrop.py).')

hdr_anchor = "print(f'[patch07] CAM_DROPOUT={CAM_DROPOUT}', flush=True)\n"
if pol.count(hdr_anchor) != 1:
    die('patch07 header line not found exactly once.')

helpers = '''import torch.nn.functional as _F  # [patch08]
AUG = [a for a in os.environ.get('AUG', '').split(',') if a]
TEST_CORRUPT = os.environ.get('TEST_CORRUPT', '')
print(f'[patch08] AUG={AUG} TEST_CORRUPT={TEST_CORRUPT!r}', flush=True)
AUG_PAD = 24
TEST_SHIFT = 20

def _shift_images(image, pad, fixed=None):
    # image: (B, num_cam, C, H, W) in [0, 1]
    B, N, C, H, W = image.shape
    x = _F.pad(image.reshape(B * N, C, H, W), (pad, pad, pad, pad), mode='replicate')
    out = []
    for i in range(B * N):
        if fixed is None:
            ox, oy = [int(v) for v in torch.randint(0, 2 * pad + 1, (2,))]
        else:
            ox, oy = pad + fixed, pad + fixed
        out.append(x[i, :, oy:oy + H, ox:ox + W])
    return torch.stack(out).reshape(B, N, C, H, W)

def _color_jitter(image):
    B = image.shape[0]
    shp = (B,) + (1,) * (image.dim() - 1)
    def u(lo, hi, s=shp):
        return torch.empty(s, device=image.device, dtype=image.dtype).uniform_(lo, hi)
    x = image * u(0.7, 1.3)                                    # brightness
    m = x.mean(dim=(-3, -2, -1), keepdim=True)
    x = (x - m) * u(0.7, 1.3) + m                              # contrast
    g = x.mean(dim=-3, keepdim=True)
    x = (x - g) * u(0.7, 1.3) + g                              # saturation
    x = x * u(0.9, 1.1, (B,) + (1,) * (image.dim() - 4) + (3, 1, 1))  # per-channel tint
    return x.clamp(0, 1)

def _test_corrupt(image, name):
    if name == 'dark':
        return image * 0.6
    if name == 'tint':
        gain = torch.tensor([1.25, 1.0, 0.75], device=image.device, dtype=image.dtype)
        return (image * gain.view(*([1] * (image.dim() - 3)), 3, 1, 1)).clamp(0, 1)
    if name == 'shift':
        return _shift_images(image, TEST_SHIFT, fixed=TEST_SHIFT)
    if name == 'noise':
        return (image + 0.05 * torch.randn_like(image)).clamp(0, 1)
    raise ValueError(f'unknown TEST_CORRUPT {name}')
'''

i_cls = pol.find('class ACTPolicy')
anchor = '        image = normalize(image)\n'
i_anchor = pol.find(anchor, i_cls)
i_next = pol.find('\nclass ', i_cls + 10)
if i_cls < 0 or i_anchor < 0 or (i_next > 0 and i_anchor > i_next):
    die('"image = normalize(image)" not found inside ACTPolicy.')

call_code = f'''        # {MARK} augmentation (training) / corruption (test only)
        if actions is not None:
            if 'shift' in AUG: image = _shift_images(image, AUG_PAD)
            if 'color' in AUG: image = _color_jitter(image)
        elif TEST_CORRUPT:
            image = _test_corrupt(image, TEST_CORRUPT)
'''
new = pol[:i_anchor] + call_code + pol[i_anchor:]
new = new.replace(hdr_anchor, hdr_anchor + helpers, 1)

shutil.copy(POLICY, POLICY + '.bak08')
open(POLICY, 'w').write(new)
os.makedirs(PATCH_DIR, exist_ok=True)
out = os.path.join(PATCH_DIR, '08_aug_policy.diff')
with open(out, 'w') as fh:
    subprocess.run(['diff', '-u', POLICY + '.bak08', POLICY], stdout=fh)
print('diff saved:', out)
print('ALL PATCHES OK')
