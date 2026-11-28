#!/usr/bin/env python
"""Sanity check + report figure for patch08: applies every augmentation / corruption to a real
training frame and saves ~/act_figures_out/fig_aug_examples.png. Run with PYTHONPATH=~/act_exp/detr."""
import os, sys
sys.path.insert(0, os.path.expanduser('~/act_exp'))
import h5py, torch, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import policy as p

torch.manual_seed(0)
ep = os.path.expanduser('~/act_data/sim_transfer_cube_scripted/episode_0.hdf5')
with h5py.File(ep, 'r') as f:
    frame = f['/observations/images/top'][150]            # (480, 640, 3) uint8
img = torch.from_numpy(frame).float().div(255).permute(2, 0, 1)[None, None]  # (1,1,3,H,W)

batch = img.repeat(3, 1, 1, 1, 1)
panels = [('original', img[0, 0])]
sh = p._shift_images(batch, p.AUG_PAD)
cj = p._color_jitter(batch)
panels += [(f'train: random shift #{i+1}', sh[i, 0]) for i in range(2)]
panels += [(f'train: color jitter #{i+1}', cj[i, 0]) for i in range(3)]
for c in ['dark', 'tint', 'shift', 'noise']:
    out = p._test_corrupt(img, c)
    assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1, c
    panels.append((f'test: {c}', out[0, 0]))
assert sh.shape == batch.shape and cj.shape == batch.shape

fig, axes = plt.subplots(2, 5, figsize=(16, 5.4))
for ax, (title, im) in zip(axes.flat, panels):
    ax.imshow(im.permute(1, 2, 0).numpy()); ax.set_title(title, fontsize=10); ax.axis('off')
fig.suptitle('Patch 08: training augmentations (top/middle) and test-time corruptions', fontsize=12)
fig.tight_layout()
out_dir = os.path.expanduser('~/act_figures_out'); os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, 'fig_aug_examples.png'), dpi=120)
print('AUG_CHECK_OK ->', os.path.join(out_dir, 'fig_aug_examples.png'))
