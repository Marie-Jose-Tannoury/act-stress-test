import os  # [patch07]
import torch
CAM_DROPOUT = float(os.environ.get('CAM_DROPOUT', '0'))
print(f'[patch07] CAM_DROPOUT={CAM_DROPOUT}', flush=True)
import torch.nn.functional as _F  # [patch08]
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
    if name.startswith('noise'):  # [patch11] 'noise' = std 0.05, 'noise0.02' = std 0.02
        std = float(name[5:]) if len(name) > 5 else 0.05
        return (image + std * torch.randn_like(image)).clamp(0, 1)
    raise ValueError(f'unknown TEST_CORRUPT {name}')
import torch
import torch.nn as nn
from torch.nn import functional as F
import torchvision.transforms as transforms

from detr.main import build_ACT_model_and_optimizer, build_CNNMLP_model_and_optimizer
import IPython
e = IPython.embed

class ACTPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_ACT_model_and_optimizer(args_override)
        self.model = model # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = args_override['kl_weight']
        self.input_mode = args_override.get('input_mode', 'full'); print(f'input_mode={self.input_mode}')
        print(f'KL Weight {self.kl_weight}')

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image, qpos = apply_input_mode(getattr(self, 'input_mode', 'full'), image, qpos)
        # [patch07] camera dropout, training only (actions given). Black = zeros before normalization.
        if actions is not None and CAM_DROPOUT > 0:
            keep = (torch.rand(image.shape[0], *([1] * (image.dim() - 1)), device=image.device) > CAM_DROPOUT).to(image.dtype)
            image = image * keep
        # [patch08] augmentation (training) / corruption (test only)
        if actions is not None:
            if 'shift' in AUG: image = _shift_images(image, AUG_PAD)
            if 'color' in AUG: image = _color_jitter(image)
            if 'noise' in AUG: image = (image + 0.08 * torch.rand(image.shape[0], *([1] * (image.dim() - 1)), device=image.device) * torch.randn_like(image)).clamp(0, 1)  # [patch09]
        elif TEST_CORRUPT:
            image = _test_corrupt(image, TEST_CORRUPT)
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, :self.model.num_queries]
            is_pad = is_pad[:, :self.model.num_queries]

            a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad)
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction='none')
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict['l1'] = l1
            loss_dict['kl'] = total_kld[0]
            loss_dict['loss'] = loss_dict['l1'] + loss_dict['kl'] * self.kl_weight
            return loss_dict
        else: # inference time
            a_hat, _, (_, _) = self.model(qpos, image, env_state) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer


class CNNMLPPolicy(nn.Module):
    def __init__(self, args_override):
        super().__init__()
        model, optimizer = build_CNNMLP_model_and_optimizer(args_override)
        self.model = model # decoder
        self.optimizer = optimizer

    def __call__(self, qpos, image, actions=None, is_pad=None):
        env_state = None # TODO
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
        image, qpos = apply_input_mode(getattr(self, 'input_mode', 'full'), image, qpos)
        image = normalize(image)
        if actions is not None: # training time
            actions = actions[:, 0]
            a_hat = self.model(qpos, image, env_state, actions)
            mse = F.mse_loss(actions, a_hat)
            loss_dict = dict()
            loss_dict['mse'] = mse
            loss_dict['loss'] = loss_dict['mse']
            return loss_dict
        else: # inference time
            a_hat = self.model(qpos, image, env_state) # no action, sample from prior
            return a_hat

    def configure_optimizers(self):
        return self.optimizer

def kl_divergence(mu, logvar):
    if mu is None:  # --no_cvae: no latent distribution, KL = 0
        z = torch.zeros(1, device='cuda'); return z, z, z
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)

    return total_kld, dimension_wise_kld, mean_kld


# ===== input ablations (our project) =====
def apply_input_mode(mode, image, qpos):
    """image: [B, n_cam, 3, H, W] in [0, 1]; qpos: [B, 14]. Applied identically in training and evaluation."""
    import torch.nn.functional as F
    if mode == 'full':
        return image, qpos
    if mode == 'blind':
        return torch.zeros_like(image), qpos
    if mode == 'noqpos':
        return image, torch.zeros_like(qpos)
    if mode == 'gray':
        return image.mean(dim=2, keepdim=True).expand_as(image).contiguous(), qpos
    if mode in ('half', 'quarter'):
        f = 2 if mode == 'half' else 4
        B, N, C, H, W = image.shape
        x = F.interpolate(image.reshape(B * N, C, H, W), size=(H // f, W // f), mode='bilinear', align_corners=False)
        return x.reshape(B, N, C, H // f, W // f), qpos
    raise ValueError(f'unknown input_mode {mode}')
