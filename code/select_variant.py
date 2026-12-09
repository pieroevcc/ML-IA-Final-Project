"""Pre-task model selection: compare the variants trained under one folder on the VALIDATION set only.

  python select_variant.py runs/sel_brain     # writes selection.md + winner.txt in that folder

Rule (fixed before training): best primary val metric (Dice if the val set has masks, else MSE).
If a Diff- variant is within 2% of that best, pick it instead: it is diffeomorphic for (almost) free.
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
for ck_path in sorted(glob.glob(os.path.join(root, "*", "best.pt"))):
    model, ck = fnet.load_model(ck_path, dev)
    rows.append({"run": os.path.dirname(ck_path), "variant": fnet.variant_name(ck["args"]),
                 "diff": ck["args"].get("diff", False), "params": fnet.n_params(model),
                 "band": f"{ck['args'].get('in_frac', 0.5):g} / {ck['args'].get('out_frac', 0.25):g}", "HW": f"{ck['H']}x{ck['W']}",
                 "val_mse": ck["val_mse"], "val_dice": ck["val_dice"], "val_negj": ck["val_negj"],
                 "time": fnet.inference_time(model, ck["H"], ck["W"]), "step": ck["step"]})
assert rows, f"no */best.pt under {root}"

use_dice = not math.isnan(rows[0]["val_dice"])
key, sign = ("val_dice", -1) if use_dice else ("val_mse", 1)  # sign: lower sign*metric is better
best = min(rows, key=lambda r: sign * r[key])
close = [r for r in rows if r["diff"] and abs(r[key] - best[key]) <= 0.02 * abs(best[key])]
win = min(close, key=lambda r: sign * r[key]) if close and not best["diff"] else best

lines = [f"# Selection on the validation set ({root})", "",
         f"Primary metric: val {'Dice (higher is better)' if use_dice else 'MSE (lower is better)'}; "
         f"a Diff- variant within 2% of the best is preferred. Inference = seconds per pair, batch 1, {fnet.device_note()}.", "",
         "| variant | band in / out | image | params | val MSE | val Dice | val %|J|<0 | GPU (s) | CPU (s) | best step |",
         "|---|---|---|---|---|---|---|---|---|---|"]
lines += [f"| {'**' + r['variant'] + '**' if r is win else r['variant']} | {r['band']} | {r['HW']} | {r['params']:,} | {r['val_mse']:.5f} | "
          f"{r['val_dice']:.4f} | {r['val_negj']:.3f} | {r['time'][0]:.4f} | {r['time'][1]:.4f} | {r['step']} |" for r in rows]
lines += ["", f"Selected: **{win['variant']}** ({win['run']})"]
open(os.path.join(root, "selection.md"), "w").write("\n".join(lines) + "\n")
open(os.path.join(root, "winner.txt"), "w").write(win["run"])
a = torch.load(os.path.join(win["run"], "best.pt"), map_location="cpu")["args"]  # flags to retrain the winner
open(os.path.join(root, "winner_flags.txt"), "w").write(  # variant only: the band flags are set by ablation.slurm
    f"--cascades {a['cascades']}" + (" --diff" if a["diff"] else ""))
print("\n".join(lines))
