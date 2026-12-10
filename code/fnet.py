"""Fourier-Net+ (2D) adapted from github.com/xi-jia/Fourier-Net ("2D Fourier-Net+"), plus data + metrics.

Changes vs. the original repo code (Models.py):
  * batched FFTs (original squeezes the batch dim -> only batch size 1 worked)
  * band crop / zero-pad computed from image size (original hardcoded 160x192: [40:120,48:144], pad (72,72,60,60))
  * the 4-step cascade is a loop; the math is identical (warp -> band-limit -> net -> pad spectrum -> compose)

Variants (paper naming): n_cascade=1 -> Fourier-Net+, n_cascade=K -> KxFourier-Net+,
diff=True -> Diff-*: the composed output is a stationary velocity, exponentiated once by 7 scaling-and-squaring steps.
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
# 3x3 conv followed by PReLU.
def _conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.PReLU())


# 2x transposed-conv upsampling followed by PReLU.
def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 2, 2), nn.PReLU())


class Net_1_4(nn.Module):
    """Same layers as the repo's Net_1_4: input (H/2,W/2) band-limited pair -> (H/4,W/4) displacement."""

    # Build the encoder and decoder with c base channels.
    def __init__(self, c=8):
        super().__init__()
        self.enc = nn.Sequential(
            _conv(2, c), _conv(c, c),
            _conv(c, 2 * c, 2), _conv(2 * c, 2 * c),
            _conv(2 * c, 4 * c, 2), _conv(4 * c, 4 * c),
            _conv(4 * c, 8 * c, 2), _conv(8 * c, 4 * c))
        self.dec = nn.Sequential(
            _up(4 * c, 4 * c), _conv(4 * c, 4 * c), _conv(4 * c, 2 * c),
            _up(2 * c, 2 * c), _conv(2 * c, c),
            nn.Conv2d(c, 2, 3, 1, 1, bias=False))

    # Predict a low-res displacement from the stacked image pair.
    def forward(self, x, y):
        return self.dec(self.enc(torch.cat([x, y], 1)))


# Warp an image by a displacement field.
def warp(img, flow, mode="bilinear"):
    """flow: (N,2,H,W) in normalized [-1,1] units, channel 0 = row (h), channel 1 = col (w). Same as repo."""
    H, W = img.shape[-2:]
    gh, gw = torch.meshgrid(torch.linspace(-1, 1, H, device=flow.device),
                            torch.linspace(-1, 1, W, device=flow.device), indexing="ij")
    grid = torch.stack((gw + flow[:, 1], gh + flow[:, 0]), dim=3)
    return F.grid_sample(img, grid, mode=mode, align_corners=True, padding_mode="border")


# Integrate a velocity field into a displacement by scaling and squaring.
def expv(v, steps=7):
    """Scaling and squaring: stationary velocity v -> diffeomorphic displacement (paper: 7 steps)."""
    u = v / 2 ** steps
    for _ in range(steps):
        u = u + warp(u, u)
    return u


class FourierNetPlus(nn.Module):
    # Build K cascaded networks for H x W images.
    def __init__(self, H, W, start_channel=16, n_cascade=4, diff=False):
        """Paper's 2D band sizes: input images keep H/2 x W/2, the predicted field is H/4 x W/4."""
        super().__init__()
        assert H % 16 == 0 and W % 16 == 0, f"image size {H}x{W} must be divisible by 16 (pad the images)"
        self.H, self.W, self.diff = H, W, diff
        self.nets = nn.ModuleList(Net_1_4(start_channel) for _ in range(n_cascade))

    # Band-limit an image to its central frequencies.
    def low(self, x):
        """Keep the centre (H/2 x W/2) of the shifted spectrum -> smaller band-limited image."""
        H, W = self.H, self.W
        f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))[..., H // 4:H // 4 + H // 2, W // 4:W // 4 + W // 2]
        return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))).real

    # Zero-pad a low-res field's spectrum to full resolution.
    def up(self, d):
        """Zero-pad the low-res displacement's spectrum back to (H,W) -> full-res band-limited field."""
        h, w = d.shape[-2:]
        ph, pw = (self.H - h) // 2, (self.W - w) // 2
        f = F.pad(torch.fft.fftshift(torch.fft.fft2(d), dim=(-2, -1)), (pw, pw, ph, ph))
        return torch.fft.ifft2(torch.fft.ifftshift(f, dim=(-2, -1))).real

    # Register x to y: run the cascades, compose their fields, integrate if Diff.
    def forward(self, x, y, return_v=False):
        """Composes the cascades' fields into v. Diff integrates v once, after the last cascade (paper Sec. 3.3).
        return_v=True also returns v, the pre-integration field the smoothness loss is computed on."""
        y_low, v = self.low(y), None
        for net in self.nets:
            xi = x if v is None else warp(x, v)
            d = self.up(net(self.low(xi), y_low))
            v = d if v is None else warp(v, d) + d
        flow = expv(v) if self.diff else v
        return (flow, v) if return_v else flow


# Mean seconds per predict-and-warp pass after 10 warm-up passes.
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


# GPU and CPU seconds per pair at batch size 1.
def inference_time(model, H, W, reps=100):
    """Seconds per pair (batch 1: predict the flow + warp the moving image) -> (GPU or nan, CPU).
    GPU is synchronized; CPU uses torch's threads (= cores Slurm gave the job)."""
    gpu = _time(model, H, W, reps) if next(model.parameters()).is_cuda else float("nan")
    return gpu, _time(copy.deepcopy(model).cpu(), H, W, max(reps // 2, 1))


# Describe the GPU, CPU and thread count used for timing.
def device_note():
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "no GPU"
    try:  # Linux (Rivanna)
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        import platform
        cpu = platform.processor() or "unknown CPU"
    return f"GPU = {gpu}, CPU = {cpu}, {torch.get_num_threads()} threads"


# Load a checkpoint and rebuild its model in eval mode.
def load_model(ckpt, dev):
    """Rebuild the variant a checkpoint was trained with."""
    ck = torch.load(ckpt, map_location=dev)
    a = ck["args"]
    m = FourierNetPlus(ck["H"], ck["W"], n_cascade=a["cascades"], diff=a["diff"])
    m.load_state_dict(ck["model"])
    return m.to(dev).eval(), ck


# Paper name of a variant, e.g. Diff-4xFourier-Net+.
def variant_name(args):
    k = args["cascades"]
    return ("Diff-" if args["diff"] else "") + (f"{k}x" if k > 1 else "") + "Fourier-Net+"


# Total number of model parameters.
def n_params(model):
    return sum(p.numel() for p in model.parameters())


# Squared-gradient smoothness penalty on a field.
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
BRAIN_PAD = ((6, 6), (2, 2))  # 100x76 -> 112x80


# Load a dataset split as images, masks, same-class pairs and names.
def load(dataset, split):
    """Returns imgs (M,1,H,W) float32 in [0,1], segs (M,1,H,W) int or None, pairs (P,2) = [moving, fixed], names."""
    root = DEFAULT_DATA[dataset]
    if dataset == "brain":
        if split == "train":
            a, s = np.load(os.path.join(root, "brain_train_image_final.npy")), None
        else:
            a = np.load(os.path.join(root, "brain_test_image_for_registration.npy"))
            s = np.load(os.path.join(root, "brain_test_label_for_registration.npy")).astype(np.int64)
        N = len(a)  # (N,2,100,76): slice 0 = fixed, slice 1 = moving
        pad = ((0, 0), (0, 0)) + BRAIN_PAD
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
        if dataset == "mnist":
            idx = np.random.RandomState(g).permutation(len(files))
            k = max(2, round(0.2 * len(files)))
            files = [files[i] for i in (idx[:k] if split == "test" else idx[k:])]
        for f in files:
            im = np.asarray(Image.open(f).convert("L"), np.float32) / 255.0
            if im.mean() > 0.5:
                im = 1.0 - im
            imgs.append(im)
            groups.append(g)
            names.append(f"{cls}/{os.path.relpath(f, os.path.join(root, cls))}")
    imgs, groups = np.stack(imgs)[:, None], np.array(groups)
    segs = (imgs > 0.5).astype(np.int64)
    pairs = np.array([(i, j) for i in range(len(imgs)) for j in range(len(imgs))
                      if i != j and groups[i] == groups[j]])
    return imgs, segs, pairs, names


# ----------------------------------------------------------------------------- metrics
# Mean Dice over foreground labels.
def dice(pred, gt):
    """Mean Dice over foreground labels present in gt (repo convention)."""
    ds = [2.0 * np.sum((pred == k) & (gt == k)) / (np.sum(pred == k) + np.sum(gt == k))
          for k in np.unique(gt) if k != 0]
    return float(np.mean(ds)) if ds else np.nan


# Boundary pixels of a binary mask.
def _surface(m):
    return m & ~ndimage.binary_erosion(m)


# HD and HD95 between label boundaries.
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


# Per-pixel Jacobian determinant of the deformation.
def jacobian_det(flow):
    """flow (2,H,W) normalized units -> det of Jacobian of phi(x) = x + u(x), in pixel units."""
    H, W = flow.shape[-2:]
    uh, uw = flow[0] * (H - 1) / 2, flow[1] * (W - 1) / 2
    duh_dh, duh_dw = np.gradient(uh)
    duw_dh, duw_dw = np.gradient(uw)
    return (1 + duh_dh) * (1 + duw_dw) - duh_dw * duw_dh


if __name__ == "__main__":
    for H, W in [(64, 64), (112, 80)]:
        m = FourierNetPlus(H, W)
        x = torch.rand(3, 1, H, W)
        f = m(x, torch.rand(3, 1, H, W))
        assert f.shape == (3, 2, H, W), f.shape
        z = torch.zeros(3, 2, H, W)
        assert torch.allclose(warp(x, z), x, atol=1e-4), "zero flow must be identity"
        assert np.allclose(jacobian_det(z[0].numpy()), 1)
    m = FourierNetPlus(64, 64)
    assert torch.allclose(m.up(torch.ones(1, 2, 16, 16)), torch.full((1, 2, 64, 64), 1 / 16), atol=1e-5)
    g = np.zeros((20, 20), int); g[5:15, 5:15] = 1
    assert dice(g, g) == 1.0 and hausdorff(g, g) == (0.0, 0.0)
    s = np.roll(g, 3, axis=0)
    assert abs(hausdorff(s, g)[0] - 3) < 1e-6
    fold = np.zeros((2, 20, 20)); fold[0] = -np.linspace(-1, 1, 20)[:, None] * 2
    assert (jacobian_det(fold) < 0).all()
    m1, m4d = FourierNetPlus(64, 64, n_cascade=1), FourierNetPlus(64, 64, n_cascade=4, diff=True)
    f, v = m4d(x[:, :, :64, :64], x[:, :, :64, :64], return_v=True)
    assert f.shape == (3, 2, 64, 64) and torch.allclose(f, expv(v))  # Diff-4x integrates once, after the last cascade
    assert n_params(m4d) == 4 * n_params(m1)
    assert torch.allclose(expv(torch.zeros(1, 2, 64, 64)), torch.zeros(1, 2, 64, 64))
    torch.manual_seed(0)
    v = m1.up(torch.randn(1, 2, 16, 16) * 0.6)
    raw, ex = (100 * np.mean(jacobian_det(f[0].numpy()) < 0) for f in (v, expv(v)))
    assert raw > 1 and ex < raw / 5, (raw, ex)
    assert inference_time(m1, 64, 64, reps=2)[1] > 0
    print("fnet self-check OK")
