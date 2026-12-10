"""Train 2D Fourier-Net+ (unsupervised: MSE + smoothness).

  python train.py --dataset brain --iters 30000 --out runs/sel_brain/cascades4
  python train.py --dataset mnist --iters 10000 --out runs/sel_mnist/cascades4
"""
import argparse
import os
import time
import numpy as np
import torch
import fnet

BS, LR, SMTH, VAL_EVERY, N_VAL, SEED = 16, 1e-4, 0.01, 1000, 1000, 0

p = argparse.ArgumentParser()
p.add_argument("--dataset", choices=["brain", "mnist"], required=True)
p.add_argument("--iters", type=int, default=30000)
p.add_argument("--cascades", type=int, default=4, help="K: 1 = Fourier-Net+, 4 = 4xFourier-Net+")
p.add_argument("--diff", action="store_true", help="Diff- variant: velocity + scaling and squaring")
p.add_argument("--out", required=True)
a = p.parse_args()

torch.manual_seed(SEED)
rng = np.random.RandomState(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(a.out, exist_ok=True)

imgs, segs, pairs, _ = fnet.load(a.dataset, "train")

# hold out 10% of moving images for model selection; their pairs never appear in training
movers = np.unique(pairs[:, 0])
val_imgs = rng.choice(movers, max(1, len(movers) // 10), replace=False)
in_val = np.isin(pairs, val_imgs)
tr_pairs = pairs[~in_val.any(1)]
seen = set()


# Drop images already seen, so exact duplicates appear once.
def distinct(ids):
    """Keep the first copy of each image not seen before (the brain file repeats its 3 templates)."""
    keep = []
    for i in ids:
        key = imgs[i].tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return np.array(keep)


if a.dataset == "brain":  # random pairs of distinct images; validation fixed images are unseen, like the test template
    pool = distinct(np.unique(tr_pairs))
    val_imgs = distinct(val_imgs)
    va_pairs = np.array([(i, j) for i in val_imgs for j in val_imgs if i != j])
    print(f"brain: {len(pool)} distinct train images, {len(val_imgs)} val images", end=", ")
else:
    va_pairs = pairs[in_val[:, 0]]
    print(f"mnist: {len(tr_pairs)} train pairs", end=", ")
va_pairs = va_pairs[np.random.RandomState(123).permutation(len(va_pairs))[:N_VAL]]
print(f"{len(va_pairs)} val pairs, image size {imgs.shape[-2:]}, device {dev}")

X = torch.from_numpy(imgs).to(dev)
H, W = imgs.shape[-2:]
model = fnet.FourierNetPlus(H, W, n_cascade=a.cascades, diff=a.diff).to(dev)
print(fnet.variant_name(vars(a)), f"{fnet.n_params(model):,} params")
opt = torch.optim.Adam(model.parameters(), lr=LR)


# Score the model on the validation pairs.
def validate():
    """Validation MSE, Dice if masks exist, % negative det(J)."""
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

best, t0 = float("inf"), time.time()
for step in range(1, a.iters + 1):
    if a.dataset == "brain":
        i = rng.randint(len(pool), size=BS)
        pr = pool[np.stack([i, (i + rng.randint(1, len(pool), size=BS)) % len(pool)], 1)]  # never self-paired
    else:
        pr = tr_pairs[rng.randint(len(tr_pairs), size=BS)]
    mov, fix = X[pr[:, 0]], X[pr[:, 1]]
    flow, v = model(mov, fix, return_v=True)
    sim = torch.mean((fix - fnet.warp(mov, flow)) ** 2)
    smo = fnet.smoothloss(v)
    loss = sim + SMTH * smo
    opt.zero_grad()
    loss.backward()
    opt.step()

    if step % VAL_EVERY == 0 or step == 1 or step == a.iters:
        vm, vd, vj = validate()
        if vm < best:
            best = vm
            torch.save({"model": model.state_dict(), "H": H, "W": W, "args": vars(a),
                        "val_mse": vm, "val_dice": vd, "val_negj": vj}, os.path.join(a.out, "best.pt"))
        print(f"step {step:6d}  loss {loss.item():.5f}  sim {sim.item():.5f}  smooth {smo.item():.4f}  "
              f"val_mse {vm:.5f}  val_dice {vd:.4f}  val_negj {vj:.3f}%  {time.time() - t0:.0f}s", flush=True)
print("done ->", a.out)
