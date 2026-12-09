"""Evaluate a trained checkpoint: Dice, HD, HD95, % negative Jacobian determinant + 4 example figures.

  python evaluate.py --ckpt runs/brain_.../best.pt --dataset brain
  python evaluate.py --ckpt runs/mnist_.../best.pt --dataset mnist       # training domain (held-out digits)
  python evaluate.py --ckpt runs/mnist_.../best.pt --dataset quickdraw   # unseen domain
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import fnet

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--dataset", choices=["brain", "mnist", "quickdraw"], required=True)
p.add_argument("--data", default=None)
p.add_argument("--n_pairs", type=int, default=500)
p.add_argument("--out", default=None)
a = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ck = fnet.load_model(a.ckpt, dev)
gpu_s, cpu_s = fnet.inference_time(model, ck["H"], ck["W"])
out = a.out or os.path.join(os.path.dirname(a.ckpt), f"eval_{a.dataset}")
os.makedirs(out, exist_ok=True)

imgs, segs, pairs, names = fnet.load(a.dataset, "test", a.data, ck["args"].get("pad32", False))
seg_note = "ground-truth masks" if a.dataset == "brain" else "thresholded foreground (>0.5)"
assert imgs.shape[-2:] == (ck["H"], ck["W"]), "test images must match the training image size"
if len(pairs) > a.n_pairs:  # QuickDraw has ~2k within-class pairs; MNIST/brain are evaluated in full
    pairs = pairs[np.random.RandomState(0).permutation(len(pairs))[:a.n_pairs]]
show = set(np.linspace(0, len(pairs) - 1, 4).astype(int))  # 4 example figures spread over the pairs
labels = [k for k in np.unique(segs) if k != 0]
X = torch.from_numpy(imgs).to(dev)
S = torch.from_numpy(segs).float().to(dev)
rows, keep = [], []
with torch.no_grad():
    for k in range(0, len(pairs), 64):
        mi, fi = pairs[k:k + 64, 0], pairs[k:k + 64, 1]
        flow = model(X[mi], X[fi])
        wimg = fnet.warp(X[mi], flow).cpu().numpy()
        wseg = fnet.warp(S[mi], flow, mode="nearest").cpu().numpy().astype(np.int64)
        flow = flow.cpu().numpy()
        for b, (i, j) in enumerate(zip(mi, fi)):
            jd = fnet.jacobian_det(flow[b])
            hd, hd95 = fnet.hausdorff(wseg[b, 0], segs[j, 0])
            hd0, hd950 = fnet.hausdorff(segs[i, 0], segs[j, 0])
            rows.append({
                "moving": names[i], "fixed": names[j],
                "dice_before": fnet.dice(segs[i, 0], segs[j, 0]), "dice": fnet.dice(wseg[b, 0], segs[j, 0]),
                "hd_before": hd0, "hd": hd, "hd95_before": hd950, "hd95": hd95,
                **({f"dice_label{lab}": fnet.dice((wseg[b, 0] == lab).astype(int), (segs[j, 0] == lab).astype(int))
                    for lab in labels} if len(labels) > 1 else {}),
                "neg_jac_pct": 100.0 * np.mean(jd < 0),
                "mse_before": float(np.mean((imgs[i] - imgs[j]) ** 2)), "mse": float(np.mean((wimg[b] - imgs[j]) ** 2)),
            })
            if k + b in show:
                keep.append((i, j, wimg[b, 0], flow[b], jd, wseg[b, 0]))

with open(os.path.join(out, "per_pair.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

metrics = [k for k in rows[0] if k not in ("moving", "fixed")]
summary = {k: (np.nanmean([r[k] for r in rows]), np.nanstd([r[k] for r in rows])) for k in metrics}
lines = [f"# {a.dataset} | {fnet.variant_name(ck['args'])} | ckpt {a.ckpt} | {len(rows)} pairs | masks: {seg_note}", "",
         f"Inference (s/pair, batch 1, flow + warp): GPU {gpu_s:.4f}, CPU {cpu_s:.4f} ({fnet.device_note()}), "
         f"{fnet.n_params(model):,} params", "",
         "| metric | mean | std |", "|---|---|---|"]
lines += [f"| {k} | {m:.4f} | {s:.4f} |" for k, (m, s) in summary.items()]
open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))


def grid_plot(ax, flow, step=4):
    H, W = flow.shape[-2:]
    gh, gw = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    ph, pw = gh + flow[0] * (H - 1) / 2, gw + flow[1] * (W - 1) / 2
    for r in range(0, H, step):
        ax.plot(pw[r], ph[r], "g", lw=0.6)
    for c in range(0, W, step):
        ax.plot(pw[:, c], ph[:, c], "g", lw=0.6)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.set_aspect("equal")


nlab = max(int(segs.max()), 1)
for n, (i, j, wimg, flow, jd, wseg) in enumerate(keep):
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.5))
    panels = [(imgs[i, 0], "moving", "gray"), (imgs[j, 0], "fixed", "gray"), (wimg, "warped moving", "gray")]
    for k, (im, t, cm) in enumerate(panels):
        ax[0, k].imshow(im, cmap=cm, vmin=0, vmax=1)
        ax[0, k].set_title(t)
    grid_plot(ax[0, 3], flow)
    ax[0, 3].set_title("deformation grid")
    v = max(abs(jd - 1).max(), 1e-3)
    im = ax[1, 0].imshow(jd, cmap="RdBu", vmin=1 - v, vmax=1 + v)
    ax[1, 0].contour(jd < 0, levels=[0.5], colors="k", linewidths=0.8)
    ax[1, 0].set_title(f"|J|  %|J|<0 = {100 * np.mean(jd < 0):.2f}%")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046)
    for k, (sg, t) in enumerate([(segs[i, 0], "moving seg"), (segs[j, 0], "fixed seg"),
                                 (wseg, f"warped seg  Dice={fnet.dice(wseg, segs[j, 0]):.3f}")]):
        ax[1, k + 1].imshow(sg, cmap="tab20" if nlab > 1 else "gray", vmin=0, vmax=max(nlab, 1), interpolation="nearest")
        ax[1, k + 1].set_title(t)
    for x in ax.ravel():
        x.set_xticks([])
        x.set_yticks([])
    fig.suptitle(f"{a.dataset}: {names[i]} -> {names[j]}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"example_{n + 1}.png"), dpi=150)
    plt.close(fig)
print("saved ->", out)
