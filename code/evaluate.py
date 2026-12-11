"""Evaluate a trained checkpoint: Dice, HD, HD95, % negative Jacobian determinant + 4 example figures.

  python evaluate.py --ckpt runs/brain_.../best.pt --dataset brain
  python evaluate.py --ckpt runs/mnist_.../best.pt --dataset mnist       # training domain
  python evaluate.py --ckpt runs/mnist_.../best.pt --dataset quickdraw   # unseen domain
"""
import argparse
import csv
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import fnet

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--dataset", choices=["brain", "mnist", "quickdraw"], required=True)
p.add_argument("--output-dir", help="Save the summary, CSV, and figures here")
p.add_argument("--no-show", action="store_true", help="Save figures without opening the image viewer")
a = p.parse_args()
N_PAIRS = 500

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, ck = fnet.load_model(a.ckpt, dev)
gpu_s, cpu_s = fnet.inference_time(model, ck["H"], ck["W"])
out = a.output_dir or os.path.join(os.path.dirname(a.ckpt), f"eval_{a.dataset}")
os.makedirs(out, exist_ok=True)

imgs, segs, pairs, names = fnet.load(a.dataset, "test")
seg_note = "ground-truth masks" if a.dataset == "brain" else "thresholded foreground (>0.5)"
assert imgs.shape[-2:] == (ck["H"], ck["W"]), "test images must match the training image size"
if len(pairs) > N_PAIRS:
    pairs = pairs[np.random.RandomState(0).permutation(len(pairs))[:N_PAIRS]]
show = set(np.linspace(0, len(pairs) - 1, 4).astype(int))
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
                **({f"dice_before_label{lab}": fnet.dice((segs[i, 0] == lab).astype(int), (segs[j, 0] == lab).astype(int))
                    for lab in labels} if len(labels) > 1 else {}),
                **({f"dice_label{lab}": fnet.dice((wseg[b, 0] == lab).astype(int), (segs[j, 0] == lab).astype(int))
                    for lab in labels} if len(labels) > 1 else {}),
                "neg_jac_pct": 100.0 * np.mean(jd < 0),
            })
            if k + b in show:
                keep.append((i, j, wimg[b, 0], flow[b], jd, wseg[b, 0]))

with open(os.path.join(out, "per_pair.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# Format a metric as mean ± std over all test pairs.
def ms(key, nd):
    v = [r[key] for r in rows]
    return f"{np.nanmean(v):.{nd}f} ± {np.nanstd(v):.{nd}f}"


title = {"brain": "Task (a): brain MRI test", "mnist": "Task (b): MNIST test (seen domain)",
         "quickdraw": "Task (b): QuickDraw (unseen domain)"}[a.dataset]
row = "{:<21}{:<16}{:<16}{:<16}{:<16}{:<9}{}"
lines = [f"{title} | {fnet.variant_name(ck['args'])} | {len(rows)} pairs | masks: {seg_note}",
         row.format("", "Dice", "HD (px)", "HD95 (px)", "Jacobian<0 (%)", "GPU (s)", "CPU (s)"),
         row.format("Before registration", ms("dice_before", 3), ms("hd_before", 2), ms("hd95_before", 2), "-", "-", "-"),
         row.format("After registration", ms("dice", 3), ms("hd", 2), ms("hd95", 2), ms("neg_jac_pct", 3),
                    f"{gpu_s:.4f}", f"{cpu_s:.4f}")]
if len(labels) > 1:
    lab_row = "{:<21}" + "{:<16}" * len(labels)
    lines += ["", lab_row.format("Dice per label", *[f"label {lab}" for lab in labels]),
              lab_row.format("Before registration", *[ms(f"dice_before_label{lab}", 3) for lab in labels]),
              lab_row.format("After registration", *[ms(f"dice_label{lab}", 3) for lab in labels])]
text = "\n".join(lines) + "\n\n"
summary_path = os.path.join(out, "summary.txt") if a.output_dir else "runs/output.txt"
summary_mode = "w" if a.output_dir else "a"
with open(summary_path, summary_mode, encoding="utf-8") as f:
    f.write(text)
print(text)


# Draw the deformed grid of a field.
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


# Open a saved figure in the system image viewer
def show(path):
    if os.environ.get("SLURM_JOB_ID"):
        return
    if sys.platform == "win32":
        os.startfile(os.path.abspath(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif os.environ.get("DISPLAY"):
        subprocess.Popen(["xdg-open", path])


nlab = max(int(segs.max()), 1)
for n, (i, j, wimg, flow, jd, wseg) in enumerate(keep):
    # row 1: fixed, moving, warped, deformation grid | row 2: fixed seg, moving seg, warped seg, Jacobian map
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.5))
    for k, (im, t) in enumerate([(imgs[j, 0], "fixed"), (imgs[i, 0], "moving"), (wimg, "warped moving")]):
        ax[0, k].imshow(im, cmap="gray", vmin=0, vmax=1)
        ax[0, k].set_title(t)
    grid_plot(ax[0, 3], flow)
    ax[0, 3].set_title("deformation grid")
    for k, (sg, t) in enumerate([(segs[j, 0], "fixed seg"), (segs[i, 0], "moving seg"),
                                 (wseg, f"warped seg  Dice={fnet.dice(wseg, segs[j, 0]):.3f}")]):
        ax[1, k].imshow(sg, cmap="tab20" if nlab > 1 else "gray", vmin=0, vmax=max(nlab, 1), interpolation="nearest")
        ax[1, k].set_title(t)
    v = max(abs(jd - 1).max(), 1e-3)
    im = ax[1, 3].imshow(jd, cmap="RdBu", vmin=1 - v, vmax=1 + v)
    ax[1, 3].contour(jd < 0, levels=[0.5], colors="k", linewidths=0.8)
    ax[1, 3].set_title(f"|J|  %|J|<0 = {100 * np.mean(jd < 0):.2f}%")
    fig.colorbar(im, ax=ax[1, 3], fraction=0.046)
    for x in ax.ravel():
        x.set_xticks([])
        x.set_yticks([])
    fig.suptitle(f"{a.dataset}: {names[i]} -> {names[j]}")
    fig.tight_layout()
    path = os.path.join(out, f"example_{n + 1}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("figure ->", path)
    if not a.no_show:
        show(path)
print("saved ->", out)
