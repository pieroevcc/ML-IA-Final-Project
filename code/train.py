"""Train 2D Fourier-Net+ (unsupervised: MSE + smoothness, as in the repo).

  python train.py --dataset brain --iters 30000
  python train.py --dataset mnist --iters 10000
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import fnet

p = argparse.ArgumentParser()
p.add_argument("--dataset", choices=["brain", "mnist"], required=True)
p.add_argument("--data", default=None, help="dataset folder (defaults to ../<dataset folder>)")
p.add_argument("--iters", type=int, default=30000)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--smth", type=float, default=0.01, help="smoothness weight (repo 2D default 0.01)")
p.add_argument("--start_channel", type=int, default=16, help="16 = paper 2D setting (300,477 params for Fourier-Net+)")
p.add_argument("--cascades", type=int, default=4, help="K: 1 = Fourier-Net+, 4 = 4xFourier-Net+")
p.add_argument("--diff", action="store_true", help="Diff- variant: velocity + scaling and squaring")
p.add_argument("--in_frac", type=float, default=0.5, help="input band kept (paper: 1/2)")
p.add_argument("--out_frac", type=float, default=0.25, help="predicted displacement band (paper: 1/4)")
p.add_argument("--pad32", action="store_true", help="brain: pad to 128x96 (needed for --in_frac 0.25)")
p.add_argument("--val_every", type=int, default=1000)
p.add_argument("--random_pairs", action="store_true",
               help="train on random image->image pairs instead of the given pairs (brain: the 3 fixed images "
                    "otherwise get memorized and the model fails on the unseen test fixed image)")
p.add_argument("--out", default=None)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

torch.manual_seed(a.seed)
rng = np.random.RandomState(a.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = a.out or os.path.join("runs", f"{a.dataset}_K{a.cascades}{'_diff' if a.diff else ''}")
os.makedirs(out, exist_ok=True)

imgs, segs, pairs, _ = fnet.load(a.dataset, "train", a.data, a.pad32)

# hold out 10% of moving images for model selection; their pairs never appear in training
movers = np.unique(pairs[:, 0])
val_imgs = rng.choice(movers, max(1, len(movers) // 10), replace=False)
in_val = np.isin(pairs, val_imgs)
tr_pairs, va_pairs = pairs[~in_val.any(1)], pairs[in_val[:, 0]]
va_pairs = va_pairs[np.random.RandomState(123).permutation(len(va_pairs))[:200]]
pool = np.unique(tr_pairs)  # training images (val images excluded) for --random_pairs
print(f"{a.dataset}: {len(tr_pairs)} train pairs, {len(va_pairs)} val pairs, image size {imgs.shape[-2:]}, device {dev}")

X = torch.from_numpy(imgs).to(dev)
H, W = imgs.shape[-2:]
model = fnet.FourierNetPlus(H, W, a.start_channel, a.cascades, a.diff, a.in_frac, a.out_frac).to(dev)
print(fnet.variant_name(vars(a)), f"{fnet.n_params(model):,} params")
opt = torch.optim.Adam(model.parameters(), lr=a.lr)


def validate():
    """Validation MSE (label-free, picks the checkpoint), Dice if masks exist, % negative det(J)."""
    model.eval()
    mse, ds, nj = [], [], []
    with torch.no_grad():
        for k in range(0, len(va_pairs), 50):
            mi, fi = va_pairs[k:k + 50, 0], va_pairs[k:k + 50, 1]
            flow = model(X[mi], X[fi])
            mse.append(((fnet.warp(X[mi], flow) - X[fi]) ** 2).mean((1, 2, 3)).cpu().numpy())
            nj += [100.0 * np.mean(fnet.jacobian_det(f) < 0) for f in flow.cpu().numpy()]
            if segs is not None:
                ws = fnet.warp(torch.from_numpy(segs[mi]).float().to(dev), flow, mode="nearest").cpu().numpy()
                ds += [fnet.dice(w[0].astype(np.int64), segs[j, 0]) for w, j in zip(ws, fi)]
    model.train()
    return float(np.concatenate(mse).mean()), (float(np.nanmean(ds)) if ds else float("nan")), float(np.mean(nj))


log = open(os.path.join(out, "log.csv"), "w", newline="")
w = csv.writer(log)
w.writerow(["step", "loss", "sim", "smooth", "val_mse", "val_dice", "val_negj"])
best, t0 = float("inf"), time.time()
for step in range(1, a.iters + 1):
    pr = pool[rng.randint(len(pool), size=(a.bs, 2))] if a.random_pairs else tr_pairs[rng.randint(len(tr_pairs), size=a.bs)]
    mov, fix = X[pr[:, 0]], X[pr[:, 1]]
    flow = model(mov, fix)
    sim = torch.mean((fix - fnet.warp(mov, flow)) ** 2)
    smo = fnet.smoothloss(flow)
    loss = sim + a.smth * smo
    opt.zero_grad()
    loss.backward()
    opt.step()

    if step % a.val_every == 0 or step == 1 or step == a.iters:
        vm, vd, vj = validate()
        w.writerow([step, loss.item(), sim.item(), smo.item(), vm, vd, vj])
        log.flush()
        ckpt = {"model": model.state_dict(), "H": H, "W": W, "args": vars(a), "step": step,
                "val_mse": vm, "val_dice": vd, "val_negj": vj, "train_s": time.time() - t0}
        torch.save(ckpt, os.path.join(out, "last.pt"))
        if vm < best:
            best = vm
            torch.save(ckpt, os.path.join(out, "best.pt"))
        print(f"step {step:6d}  loss {loss.item():.5f}  sim {sim.item():.5f}  smooth {smo.item():.4f}  "
              f"val_mse {vm:.5f}  val_dice {vd:.4f}  val_negj {vj:.3f}%  {time.time() - t0:.0f}s", flush=True)
print("done ->", out)
