"""Fourier-Net+ (2D) adapted from github.com/xi-jia/Fourier-Net ("2D Fourier-Net+"), plus data + metrics.

Changes vs. the original repo code (Models.py):
  * batched FFTs (original squeezes the batch dim -> only batch size 1 worked)
  * band crop / zero-pad computed from image size (original hardcoded 160x192: [40:120,48:144], pad (72,72,60,60))
  * the 4-step cascade is a loop; the math is identical (warp -> band-limit -> net -> pad spectrum -> compose)

Variants (paper naming): n_cascade=1 -> Fourier-Net+, n_cascade=K -> KxFourier-Net+,
diff=True -> Diff-*: each net's output is a stationary velocity, exponentiated by 7 scaling-and-squaring steps.
"""
import copy
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage


# ----------------------------------------------------------------------------- model
def _conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.PReLU())


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 2, 2), nn.PReLU())


class Net_1_4(nn.Module):
    """Same layers as the repo's Net_1_4: input (H/2,W/2) band-limited pair -> (H/4,W/4) displacement.
    n_up = number of upsampling stages after the 3 stride-2 convs: 2 (repo) -> output = input/2;
    1 -> input/4; 3 -> same size as input. n_up=2 keeps the repo's layers and checkpoint keys."""

    def __init__(self, c=8, n_up=2):
        super().__init__()
        self.enc = nn.Sequential(
            _conv(2, c), _conv(c, c),
            _conv(c, 2 * c, 2), _conv(2 * c, 2 * c),
            _conv(2 * c, 4 * c, 2), _conv(4 * c, 4 * c),
            _conv(4 * c, 8 * c, 2), _conv(8 * c, 4 * c))
        dec = [_up(4 * c, 4 * c), _conv(4 * c, 4 * c), _conv(4 * c, 2 * c)]
        dec += [_up(2 * c, 2 * c)] if n_up >= 2 else []
        dec += [_conv(2 * c, c)]
        dec += [_up(c, c), _conv(c, c)] if n_up == 3 else []  # ponytail: extra stage only for the ablation
        self.dec = nn.Sequential(*dec, nn.Conv2d(c, 2, 3, 1, 1, bias=False))

    def forward(self, x, y):
        return self.dec(self.enc(torch.cat([x, y], 1)))


def warp(img, flow, mode="bilinear"):
    """flow: (N,2,H,W) in normalized [-1,1] units, channel 0 = row (h), channel 1 = col (w). Same as repo."""
    H, W = img.shape[-2:]
    gh, gw = torch.meshgrid(torch.linspace(-1, 1, H, device=flow.device),
                            torch.linspace(-1, 1, W, device=flow.device), indexing="ij")
    grid = torch.stack((gw + flow[:, 1], gh + flow[:, 0]), dim=3)
    return F.grid_sample(img, grid, mode=mode, align_corners=True, padding_mode="border")


def expv(v, steps=7):
    """Scaling and squaring: stationary velocity v -> diffeomorphic displacement (paper: 7 steps)."""
    u = v / 2 ** steps
    for _ in range(steps):
        u = u + warp(u, u)
    return u


class FourierNetPlus(nn.Module):
    def __init__(self, H, W, start_channel=8, n_cascade=4, diff=False, in_frac=0.5, out_frac=0.25):
        """in_frac / out_frac: band kept for the input images / predicted field (paper: 1/2 and 1/4)."""
        super().__init__()
        self.H, self.W, self.diff, self.in_frac, self.out_frac = H, W, diff, in_frac, out_frac
        bh, bw, oh, ow = round(H * in_frac), round(W * in_frac), round(H * out_frac), round(W * out_frac)
        assert bh % 8 == 0 and bw % 8 == 0, f"input band {bh}x{bw} must be divisible by 8 (pad the images)"
        assert (H - oh) % 2 == 0 and (W - ow) % 2 == 0, "output band must pad evenly"
        n_up = 3 + round(np.log2(out_frac / in_frac))
        assert n_up in (1, 2, 3) and oh == bh // 8 * 2 ** n_up, "unsupported in_frac/out_frac combination"
        self.nets = nn.ModuleList(Net_1_4(start_channel, n_up) for _ in range(n_cascade))

    def low(self, x):
        """Keep the centre (in_frac*H x in_frac*W) of the shifted spectrum -> smaller band-limited image."""
        H, W = self.H, self.W
        bh, bw = round(H * self.in_frac), round(W * self.in_frac)
        f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))[..., H // 2 - bh // 2:H // 2 - bh // 2 + bh,
                                                                 W // 2 - bw // 2:W // 2 - bw // 2 + bw]
        # ponytail: rescale so every band has the paper's 1/2-band amplitude (factor 1 for the default)
        return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))).real * (4 * self.in_frac ** 2)

    def up(self, d):
        """Zero-pad the low-res displacement's spectrum back to (H,W) -> full-res band-limited field."""
        h, w = d.shape[-2:]
        ph, pw = (self.H - h) // 2, (self.W - w) // 2
        f = F.pad(torch.fft.fftshift(torch.fft.fft2(d), dim=(-2, -1)), (pw, pw, ph, ph))
        # same amplitude as the paper's 1/4 output for every out_frac (factor 1 for the default)
        return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))).real / (16 * self.out_frac ** 2)

    def forward(self, x, y):
        y_low, flow = self.low(y), None
        for net in self.nets:
            xi = x if flow is None else warp(x, flow)
            d = self.up(net(self.low(xi), y_low))
            if self.diff:  # ponytail: exponentiate per cascade; compositions of diffeomorphisms stay diffeomorphic
                d = expv(d)
            flow = d if flow is None else warp(flow, d) + d  # compose, as in the repo
        return flow


def _time(model, H, W, reps):
    dev = next(model.parameters()).device
    x, y = torch.rand(2, 1, 1, H, W, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(10):  # warm-up (cuDNN autotune, allocator)
            warp(x, model(x, y))
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            warp(x, model(x, y))
        sync()
    return (time.perf_counter() - t) / reps


def inference_time(model, H, W, reps=100):
    """Seconds per pair (batch 1: predict the flow + warp the moving image) -> (GPU or nan, CPU).
    GPU is synchronized; CPU uses torch's threads (= cores Slurm gave the job)."""
    gpu = _time(model, H, W, reps) if next(model.parameters()).is_cuda else float("nan")
    return gpu, _time(copy.deepcopy(model).cpu(), H, W, max(reps // 2, 1))


def device_note():
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
    try:  # Linux (Rivanna); elsewhere fall back to platform
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        import platform
        cpu = platform.processor() or "unknown CPU"
    return f"GPU = {gpu}, CPU = {cpu}, {torch.get_num_threads()} threads"


def load_model(ckpt, dev):
    """Rebuild the variant a checkpoint was trained with."""
    ck = torch.load(ckpt, map_location=dev)
    a = ck["args"]
    m = FourierNetPlus(ck["H"], ck["W"], a["start_channel"], a.get("cascades", 4), a.get("diff", False),
                       a.get("in_frac", 0.5), a.get("out_frac", 0.25))
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


def variant_name(args):
    k = args.get("cascades", 4)
    return ("Diff-" if args.get("diff") else "") + (f"{k}x" if k > 1 else "") + "Fourier-Net+"


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def smoothloss(flow):  # repo's 2D smoothloss
    h, w = flow.shape[-2:]
    dx = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs() / 2 * h
    dz = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs() / 2 * w
    return ((dx * dx).mean() + (dz * dz).mean()) / 2.0


# ----------------------------------------------------------------------------- data
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = {
    "brain": os.path.join(HERE, "..", "BrainMRI-Classification-Registration"),
    "mnist": os.path.join(HERE, "..", "Registration-GoogleDraw+MNIST", "Registration Datasets", "mnist"),
    "quickdraw": os.path.join(HERE, "..", "Registration-GoogleDraw+MNIST", "Registration Datasets", "google_quickdraw"),
}
BRAIN_PAD = ((6, 6), (2, 2))  # 100x76 -> 112x80 (divisible by 16)
BRAIN_PAD32 = ((14, 14), (10, 10))  # 100x76 -> 128x96 (divisible by 32: needed by the 1/4 input band)


def load(dataset, split, root=None, pad32=False):
    """Returns imgs (M,1,H,W) float32 in [0,1], segs (M,1,H,W) int or None, pairs (P,2) = [moving, fixed], names."""
    root = root or DEFAULT_DATA[dataset]
    if dataset == "brain":
        if split == "train":  # no masks for training (not needed: training is unsupervised)
            a, s = np.load(os.path.join(root, "brain_train_image_final.npy")), None
        else:
            a = np.load(os.path.join(root, "brain_test_image_for_registration.npy"))
            s = np.load(os.path.join(root, "brain_test_label_for_registration.npy")).astype(np.int64)
        N = len(a)  # (N,2,100,76); per TA: slice 0 = fixed, slice 1 = moving
        pad = ((0, 0), (0, 0)) + (BRAIN_PAD32 if pad32 else BRAIN_PAD)
        imgs = np.pad(a.astype(np.float32), pad)
        segs = None if s is None else np.pad(s, pad).reshape(N * 2, 1, *imgs.shape[-2:])
        imgs = imgs.reshape(N * 2, 1, *imgs.shape[-2:])
        pairs = np.stack([np.arange(N) * 2 + 1, np.arange(N) * 2], 1)
        names = [f"pair{i}_{r}" for i in range(N) for r in ("fixed", "moving")]
        return imgs, segs, pairs, names

    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    imgs, groups, names = [], [], []
    for g, cls in enumerate(classes):
        files = sorted(glob.glob(os.path.join(root, cls, "**", "*.png"), recursive=True))
        if dataset == "mnist":  # ponytail: fixed 80/20 split per digit; MNIST has no official test split here
            idx = np.random.RandomState(g).permutation(len(files))
            k = max(2, round(0.2 * len(files)))
            files = [files[i] for i in (idx[:k] if split == "test" else idx[k:])]
        for f in files:
            im = np.asarray(Image.open(f).convert("L"), np.float32) / 255.0
            if im.mean() > 0.5:  # dark strokes on white -> invert so foreground is bright like MNIST
                im = 1.0 - im
            imgs.append(im)
            groups.append(g)
            names.append(f"{cls}/{os.path.relpath(f, os.path.join(root, cls))}")
    imgs, groups = np.stack(imgs)[:, None], np.array(groups)
    segs = (imgs > 0.5).astype(np.int64)  # no masks shipped for MNIST/QuickDraw: thresholded foreground
    pairs = np.array([(i, j) for i in range(len(imgs)) for j in range(len(imgs))
                      if i != j and groups[i] == groups[j]])  # every within-class pair
    return imgs, segs, pairs, names


# ----------------------------------------------------------------------------- metrics
def dice(pred, gt):
    """Mean Dice over foreground labels present in gt (repo convention)."""
    ds = [2.0 * np.sum((pred == k) & (gt == k)) / (np.sum(pred == k) + np.sum(gt == k))
          for k in np.unique(gt) if k != 0]
    return float(np.mean(ds)) if ds else np.nan


def _surface(m):
    return m & ~ndimage.binary_erosion(m)


def hausdorff(pred, gt):
    """(HD, HD95) in pixels, averaged over labels present in both masks."""
    hd, hd95 = [], []
    for k in np.unique(gt):
        if k == 0:
            continue
        a, b = _surface(pred == k), _surface(gt == k)
        if not a.any() or not b.any():
            continue
        da = ndimage.distance_transform_edt(~b)[a]  # pred surface -> gt surface
        db = ndimage.distance_transform_edt(~a)[b]
        d = np.concatenate([da, db])
        hd.append(d.max())
        hd95.append(np.percentile(d, 95))
    return (float(np.mean(hd)), float(np.mean(hd95))) if hd else (np.nan, np.nan)


def jacobian_det(flow):
    """flow (2,H,W) normalized units -> det of Jacobian of phi(x) = x + u(x), in pixel units."""
    H, W = flow.shape[-2:]
    uh, uw = flow[0] * (H - 1) / 2, flow[1] * (W - 1) / 2
    duh_dh, duh_dw = np.gradient(uh)
    duw_dh, duw_dw = np.gradient(uw)
    return (1 + duh_dh) * (1 + duw_dw) - duh_dw * duw_dh


if __name__ == "__main__":  # self-check: python fnet.py
    for H, W in [(64, 64), (112, 80)]:
        m = FourierNetPlus(H, W)
        x = torch.rand(3, 1, H, W)
        f = m(x, torch.rand(3, 1, H, W))
        assert f.shape == (3, 2, H, W), f.shape
        z = torch.zeros(3, 2, H, W)
        assert torch.allclose(warp(x, z), x, atol=1e-4), "zero flow must be identity"
        assert np.allclose(jacobian_det(z[0].numpy()), 1)
    # low() of a constant image keeps the DC term; up() of a constant field stays constant
    m = FourierNetPlus(64, 64)
    assert torch.allclose(m.up(torch.ones(1, 2, 16, 16)), torch.full((1, 2, 64, 64), 1 / 16), atol=1e-5)
    g = np.zeros((20, 20), int); g[5:15, 5:15] = 1
    assert dice(g, g) == 1.0 and hausdorff(g, g) == (0.0, 0.0)
    s = np.roll(g, 3, axis=0)
    assert abs(hausdorff(s, g)[0] - 3) < 1e-6
    fold = np.zeros((2, 20, 20)); fold[0] = -np.linspace(-1, 1, 20)[:, None] * 2  # flips rows -> folding
    assert (jacobian_det(fold) < 0).all()
    # variants: shapes, params scale with K, exp(0) = identity, Diff folds less than the raw field
    m1, m4d = FourierNetPlus(64, 64, n_cascade=1), FourierNetPlus(64, 64, n_cascade=4, diff=True)
    assert m4d(x[:, :, :64, :64], x[:, :, :64, :64]).shape == (3, 2, 64, 64)
    assert n_params(m4d) == 4 * n_params(m1)
    assert torch.allclose(expv(torch.zeros(1, 2, 64, 64)), torch.zeros(1, 2, 64, 64))
    torch.manual_seed(0)
    v = m1.up(torch.randn(1, 2, 16, 16) * 0.6)  # band-limited field large enough to fold
    raw, ex = (100 * np.mean(jacobian_det(f[0].numpy()) < 0) for f in (v, expv(v)))
    assert raw > 1 and ex < raw / 5, (raw, ex)
    assert inference_time(m1, 64, 64, reps=2)[1] > 0
    # band ablation: every (in, out) setting runs, keeps the default's amplitudes, default layers unchanged
    ref = FourierNetPlus(128, 96, n_cascade=1)
    assert [k for k in ref.state_dict()] == [k for k in FourierNetPlus(112, 80, n_cascade=1).state_dict()]
    for fi, fo in [(0.5, 0.125), (0.5, 0.25), (0.5, 0.5), (0.25, 0.25)]:
        mb = FourierNetPlus(128, 96, n_cascade=1, in_frac=fi, out_frac=fo)
        assert mb(torch.rand(2, 1, 128, 96), torch.rand(2, 1, 128, 96)).shape == (2, 2, 128, 96)
        lo = mb.low(torch.ones(1, 1, 128, 96))
        assert lo.shape[-2:] == (round(128 * fi), round(96 * fi))
        assert torch.allclose(lo, torch.full_like(lo, ref.low(torch.ones(1, 1, 128, 96)).mean().item()), atol=1e-4)
        oh, ow = round(128 * fo), round(96 * fo)
        assert torch.allclose(mb.up(torch.ones(1, 2, oh, ow)), ref.up(torch.ones(1, 2, 32, 24)), atol=1e-5)
    print("fnet self-check OK")
