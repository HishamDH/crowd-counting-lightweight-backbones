"""Shared pieces of the crowd-counting experiments: paths, backbones, the counting model, the loss, corruptions, data access."""
import io
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')            # prepared datasets: data/<name>/manifest.json, images/, points/, cache/
RAW = os.path.join(ROOT, '_data')            # downloaded archives, untouched
RESULTS = os.environ.get('CROWD_RESULTS') or os.path.join(ROOT, 'results')      # the variable exists for dry runs of the pipeline only
LIMIT = int(os.environ.get('CROWD_DRY_LIMIT') or 0)                              # dry runs: use only the first images of every split
LOGS = os.path.join(ROOT, 'logs')
os.environ.setdefault('HF_HOME', os.path.join(ROOT, '_env', 'hf_cache'))
os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')

STRIDE = 8            # the density map has 1/8 of the input resolution
CROP = 384            # side of the square training crop
VAL_FRACTION = 0.10   # share of the official training images held out for model selection
SPLIT_SEED = 42

# ImageNet-1k weights without distillation, so that no backbone has an advantage from extra data or a teacher.
# 'core' backbones form the main comparison; 'reference' is the heavy network of the Bayesian-loss baseline.
MODELS = {
    'mnv2': dict(tag='mobilenetv2_100.ra_in1k', name='MobileNetV2', family='CNN', year=2018, role='core'),
    'mnv3': dict(tag='mobilenetv3_large_100.ra_in1k', name='MobileNetV3-L', family='CNN', year=2019, role='core'),
    'effb0': dict(tag='efficientnet_b0.ra_in1k', name='EfficientNet-B0', family='CNN', year=2019, role='core'),
    'mnv4': dict(tag='mobilenetv4_conv_small.e2400_r224_in1k', name='MobileNetV4-S', family='CNN', year=2024, role='core'),
    'mvit_xs': dict(tag='mobilevit_xs.cvnets_in1k', name='MobileViT-XS', family='Hybrid', year=2022, role='core'),
    'mvit_s': dict(tag='mobilevit_s.cvnets_in1k', name='MobileViT-S', family='Hybrid', year=2022, role='core'),
    'evit_b1': dict(tag='efficientvit_b1.r224_in1k', name='EfficientViT-B1', family='Hybrid', year=2023, role='core'),
    'fastvit': dict(tag='fastvit_t8.apple_in1k', name='FastViT-T8', family='Hybrid', year=2023, role='core'),
    'vgg19': dict(tag='vgg19.tv_in1k', name='VGG-19', family='CNN', year=2015, role='reference'),      # ICLR 2015 (cited version since review round 3; arXiv 2014)
}
CORE = [k for k, v in MODELS.items() if v['role'] == 'core']


# ----------------------------------------------------------------------------- the single GPU is shared with another project
OTHER = r'<coursework folder>\MSCS824_AI_Project\3_WORKING_FILES_DO_NOT_SUBMIT'
OTHER_JOBS = ('train_cv.py', 'train_multisource.py', 'external_test.py', 'external_tta.py', 'run_queue')


def other_project_busy():
    """True while the other project on this machine still needs the GPU (its last queue is unfinished or one of its jobs runs)."""
    import psutil
    try:
        done = 'QUEUE3 DONE' in open(os.path.join(OTHER, 'logs', 'queue3.log'), encoding='utf-8', errors='ignore').read()
    except OSError:
        done = True          # the other project is gone
    if not done:
        return True
    for p in psutil.process_iter(['cmdline']):
        try:
            args = ' '.join((p.info['cmdline'] or [])[1:])       # without the interpreter, which both projects share
            if not any(j in args for j in OTHER_JOBS):
                continue
            try:
                cwd = p.cwd()
            except Exception:  # noqa: BLE001
                cwd = ''
            if cwd.lower().startswith(OTHER.lower()) or 'MSCS824_AI_Project' in args:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def gpu_ok():
    return torch.cuda.is_available() and not other_project_busy()


def device(cpu=False):
    """The GPU, unless --cpu was given or the other project is using it (then the CPU, with a notice)."""
    if cpu or not torch.cuda.is_available():
        return torch.device('cpu')
    if other_project_busy():
        print('NOTICE: the GPU belongs to the other project right now; running on the CPU', flush=True)
        return torch.device('cpu')
    return torch.device('cuda')


# ----------------------------------------------------------------------------- battery guard
# On this laptop the battery drains under full GPU load although the charger is connected (about 9% per hour); at 6% Windows
# switches the machine off (system log, 2026-11-15 12:42 and 2026-11-16 00:12, "Critical Battery Trigger Met"). The experiments
# therefore pause while the battery recharges instead of running into the switch-off.
def battery_percent():
    try:
        import psutil
        b = psutil.sensors_battery()
        return None if b is None else float(b.percent)
    except Exception:  # noqa: BLE001
        return None


def battery_pause(low, high, what=''):
    """If the battery is below `low` percent, wait (GPU idle, so that it charges) until it is back at `high` percent."""
    import time
    p = battery_percent()
    if p is None or p >= low:
        return 0.0
    t0 = time.time()
    print('%s NOTICE battery at %.0f%%: %s paused until it is back at %d%%' % (time.strftime('%H:%M'), p, what or 'work', high), flush=True)
    while True:
        time.sleep(120)
        p = battery_percent()
        if p is None or p >= high:
            break
    print('%s NOTICE battery at %s%%: resumed after %.0f min' % (time.strftime('%H:%M'), '?' if p is None else '%.0f' % p, (time.time() - t0) / 60), flush=True)
    return time.time() - t0


# ----------------------------------------------------------------------------- model
class DSConv(nn.Sequential):
    """Depthwise separable 3 x 3 convolution with batch normalisation and ReLU."""

    def __init__(self, c, dilation=1):
        super().__init__(
            nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))


class Counter(nn.Module):
    """Pretrained backbone, top-down fusion of the stride 8/16/32 features, density head at stride 8.

    The decoder and the head are identical for every backbone; only the three lateral 1 x 1 convolutions
    adapt to the channel counts of the backbone.
    """

    def __init__(self, key, pretrained=True, width=128):
        super().__init__()
        import timm
        spec = MODELS[key]
        probe = timm.create_model(spec['tag'].split('.')[0], pretrained=False, features_only=True)
        red = probe.feature_info.reduction()
        idx = tuple(red.index(r) for r in (8, 16, 32))
        del probe
        local = os.path.join(ROOT, '_env', 'weights', spec['tag'] + '.safetensors')      # optional local copy of the pretrained weights
        overlay = dict(file=local) if pretrained and os.path.exists(local) else None
        self.backbone = timm.create_model(spec['tag'], pretrained=pretrained, features_only=True, out_indices=idx, pretrained_cfg_overlay=overlay)
        ch = self.backbone.feature_info.channels()
        cfg = self.backbone.pretrained_cfg
        self.mean, self.std = tuple(cfg['mean']), tuple(cfg['std'])
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width)) for c in ch])
        self.smooth16 = DSConv(width)
        self.smooth8 = DSConv(width)
        self.refine = nn.Sequential(DSConv(width, dilation=2), DSConv(width, dilation=2))
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.normal_(self.head.weight, std=0.01)      # start near an empty map; the default init starts with thousands of people per crop
        nn.init.zeros_(self.head.bias)
        self.key = key

    def forward(self, x):
        f8, f16, f32 = self.backbone(x)
        p = self.lat[2](f32)
        p = self.smooth16(self.lat[1](f16) + F.interpolate(p, size=f16.shape[-2:], mode='bilinear', align_corners=False))
        p = self.smooth8(self.lat[0](f8) + F.interpolate(p, size=f8.shape[-2:], mode='bilinear', align_corners=False))
        return torch.abs(self.head(self.refine(p)))      # non-negative density, as in the Bayesian-loss reference code

    def decoder_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('backbone.')]


def normalise(x, mean, std):
    mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- Bayesian loss (Ma et al., ICCV 2019)
# Re-implementation of the "Bayesian+" loss following the authors' public code (github.com/ZhihengCV/Bayesian-Crowd-Counting, MIT licence).
class BayesianLoss:
    def __init__(self, crop=CROP, stride=STRIDE, sigma=8.0, bg_ratio=1.0, device='cpu'):
        self.sigma, self.bg_ratio, self.crop = sigma, bg_ratio, crop
        self.cood = (torch.arange(0, crop, stride, dtype=torch.float32, device=device) + stride / 2).unsqueeze(0)

    def __call__(self, density, points, targets):
        """density: B x 1 x h x w (float32); points: list of N_i x 2 tensors (x, y) in crop pixels; targets: list of N_i weights."""
        loss = density.new_zeros(())
        for d, pts, tg in zip(density, points, targets):
            if len(pts) == 0:
                loss = loss + d.sum().abs()
                continue
            x, y = pts[:, 0:1], pts[:, 1:2]
            x_dis = -2 * x @ self.cood + x * x + self.cood * self.cood          # N x w
            y_dis = -2 * y @ self.cood + y * y + self.cood * self.cood          # N x h
            dis = (y_dis.unsqueeze(2) + x_dis.unsqueeze(1)).view(len(pts), -1)  # N x (h*w), squared distances
            min_dis = dis.min(dim=0, keepdim=True)[0].clamp(min=0.0)
            bg_dis = (self.crop * self.bg_ratio) ** 2 / (min_dis + 1e-5)
            prob = F.softmax(-torch.cat([dis, bg_dis], 0) / (2.0 * self.sigma ** 2), dim=0)   # (N+1) x (h*w)
            pred = (d.view(1, -1) * prob).sum(dim=1)
            target = torch.cat([tg, tg.new_zeros(1)])
            loss = loss + (target - pred).abs().sum()
        return loss / len(density)


def density_from_points(points, h, w, stride=STRIDE, sigma=4.0, device='cpu'):
    """Fixed-kernel ground-truth density map at 1/stride resolution (for the pixel-wise loss ablation); sums to len(points)."""
    den = torch.zeros(1, 1, h, w, device=device)
    if len(points) == 0:
        return den[0]
    hs, ws = math.ceil(h), math.ceil(w)
    ix = points[:, 0].long().clamp(0, ws - 1)
    iy = points[:, 1].long().clamp(0, hs - 1)
    den.view(-1).index_add_(0, iy * w + ix, torch.ones(len(points), device=device))
    r = int(math.ceil(3 * sigma))
    k = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-k ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    den = F.conv2d(F.pad(den, (r, r, 0, 0)), k.view(1, 1, 1, -1))
    den = F.conv2d(F.pad(den, (0, 0, r, r)), k.view(1, 1, -1, 1))
    return den[0]


# ----------------------------------------------------------------------------- corruptions for the robustness test
# Each corruption takes a float tensor 1 x 3 x H x W in [0, 1] and a severity 1..3 and returns the corrupted image.
def _gauss_blur(x, sigma):
    r = int(math.ceil(3 * sigma))
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-k ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _motion_blur(x, length):
    c = x.shape[1]
    k = torch.full((c, 1, 1, length), 1.0 / length, device=x.device, dtype=x.dtype)
    r = length // 2
    return F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k, groups=c)


def _jpeg(x, quality):
    arr = (x.clamp(0, 1) * 255).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'JPEG', quality=quality)
    out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
    return torch.from_numpy(out.copy()).permute(2, 0, 1).unsqueeze(0).to(x) / 255


def _noise(x, gen):
    """Standard normal noise drawn on the CPU, so that every model and every device sees the same noise for an image."""
    return torch.randn(x.shape, generator=gen).to(x.device, x.dtype)


def corrupt(x, kind, sev, gen=None):
    """gen: a CPU torch.Generator (needed for 'noise' and 'low_light')."""
    i = sev - 1
    if kind == 'noise':             # sensor noise
        return (x + _noise(x, gen) * (0.04, 0.08, 0.16)[i]).clamp(0, 1)
    if kind == 'low_light':         # under-exposure with the noise that a higher sensor gain brings
        return (x * (0.5, 0.3, 0.15)[i] + _noise(x, gen) * (0.01, 0.02, 0.03)[i]).clamp(0, 1)
    if kind == 'overexposure':
        return (x * (1.4, 1.8, 2.4)[i]).clamp(0, 1)
    if kind == 'low_contrast':
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - m) * (0.6, 0.4, 0.2)[i] + m).clamp(0, 1)
    if kind == 'haze':              # homogeneous haze: I = J t + A (1 - t), airlight A = 0.9
        t = (0.7, 0.5, 0.3)[i]
        return (x * t + 0.9 * (1 - t)).clamp(0, 1)
    if kind == 'defocus':
        return _gauss_blur(x, (1.0, 2.0, 4.0)[i]).clamp(0, 1)
    if kind == 'motion':            # horizontal camera shake
        return _motion_blur(x, (5, 9, 15)[i]).clamp(0, 1)
    if kind == 'jpeg':
        return _jpeg(x, (30, 15, 8)[i])
    if kind == 'low_res':           # a lower-resolution stream, enlarged back to the frame size
        f = (2, 3, 4)[i]
        h, w = x.shape[-2:]
        small = F.interpolate(x, size=(max(1, h // f), max(1, w // f)), mode='bilinear', align_corners=False, antialias=True)
        return F.interpolate(small, size=(h, w), mode='bilinear', align_corners=False).clamp(0, 1)
    raise ValueError(kind)


CORRUPTIONS = ['noise', 'low_light', 'overexposure', 'low_contrast', 'haze', 'defocus', 'motion', 'jpeg', 'low_res']
SEVERITIES = (1, 2, 3)
CONDITIONS = ['%s_%d' % (k, s) for k in CORRUPTIONS for s in SEVERITIES]


# ----------------------------------------------------------------------------- prepared data
def manifest(name):
    return json.load(open(os.path.join(DATA, name, 'manifest.json'), encoding='utf-8'))


def items(name, split):
    """Records of one split: 'train' and 'val' partition the official training images; 'test' is the official test set."""
    out = [r for r in manifest(name)['items'] if r['split'] == split]
    return out[:LIMIT] if LIMIT else out


def load_image(name, rec):
    with Image.open(os.path.join(DATA, name, rec['file'])) as im:
        return np.array(im.convert('RGB'))


def load_points(name, rec):
    """N x 3 float32: x, y in pixels of the stored image, and the mean distance to the three nearest heads."""
    return np.load(os.path.join(DATA, name, 'points', rec['id'] + '.npy'))


def cached_array(name, rec):
    """The decoded image as a memory-mapped uint8 array (written once), so that random crops need no decoding."""
    d = os.path.join(DATA, name, 'cache')
    p = os.path.join(d, rec['id'] + '.npy')
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        tmp = p + '.tmp.npy'
        np.save(tmp, load_image(name, rec))
        os.replace(tmp, p)
    return np.load(p, mmap_mode='r')


def mae_rmse(gt, pred):
    e = np.asarray(pred, float) - np.asarray(gt, float)
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean()))
