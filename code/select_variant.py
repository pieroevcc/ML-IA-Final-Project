"""Pre-task model selection: compare the variants trained under one folder on the VALIDATION set only.

  python select_variant.py runs/sel_brain     # appends the table to runs/output.txt, writes winner.txt

Rule: best primary val metric (Dice if the val set has masks, else MSE).
If a Diff- variant is within 2% of that best, pick it instead: it is diffeomorphic for (almost) free.
winner.txt holds the selected run's folder, so job.slurm knows which checkpoint to evaluate.
"""
import glob
import math
import os
import sys
import torch
import fnet

root = sys.argv[1]
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = []
# Load each variant's best checkpoint and time it.
for ck_path in sorted(glob.glob(os.path.join(root, "*", "best.pt"))):
    model, ck = fnet.load_model(ck_path, dev)
    rows.append({"run": os.path.dirname(ck_path), "variant": fnet.variant_name(ck["args"]), "dataset": ck["args"]["dataset"], "diff": ck["args"]["diff"], "val_mse": ck["val_mse"], "val_dice": ck["val_dice"], "val_negj": ck["val_negj"], "time": fnet.inference_time(model, ck["H"], ck["W"])})
assert rows, f"no */best.pt under {root}"

# Pick the best primary metric; prefer a Diff- variant within 2%.
use_dice = not math.isnan(rows[0]["val_dice"])
key, sign = ("val_dice", -1) if use_dice else ("val_mse", 1)
best = min(rows, key=lambda r: sign * r[key])
close = [r for r in rows if r["diff"] and abs(r[key] - best[key]) <= 0.02 * abs(best[key])]
win = min(close, key=lambda r: sign * r[key]) if close and not best["diff"] else best

# Write the table to runs/output.txt and the winner to winner.txt.
name = {"brain": "brain MRI", "mnist": "MNIST"}[rows[0]["dataset"]]
cols = ["Variant", "MSE"] + (["Dice"] if use_dice else []) + ["Jacobian<0 (%)", "GPU (s)", "CPU (s)"]
row = "{:<28}" + "{:<16}" * (len(cols) - 1)
lines = [f"Variant selection on the validation set: {name} | primary metric: " f"{'Dice' if use_dice else 'MSE'}", row.format(*cols)]
for r in rows:
    vals = [r["variant"], f"{r['val_mse']:.5f}"] + ([f"{r['val_dice']:.4f}"] if use_dice else [])
    lines.append(row.format(*vals, f"{r['val_negj']:.3f}", f"{r['time'][0]:.4f}", f"{r['time'][1]:.4f}"))
lines += [f"Selected: {win['variant']}", fnet.device_note(), ""]
text = "\n".join(lines) + "\n"
with open("runs/output.txt", "a", encoding="utf-8") as f:
    f.write(text)
open(os.path.join(root, "winner.txt"), "w").write(win["run"])
print(text)
