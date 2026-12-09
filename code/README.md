# Fourier-Net+ (2D) for the MLIA registration project

This is the repo's `2D Fourier-Net+` (github.com/xi-jia/Fourier-Net), adapted to any image size and to batch sizes above 1. The model math and loss (MSE + 0.01·smoothness) are unchanged.

| file | what it does |
|---|---|
| `fnet.py` | Model (all 4 variants), data loaders, metrics (Dice, HD/HD95, det(J)), inference timing. Run `python fnet.py` to self-check. |
| `train.py` | Unsupervised training. `--cascades K --diff` pick the variant. Saves `best.pt` (lowest validation MSE) and `last.pt`. |
| `select_variant.py` | Pre-task: compares the trained variants on the validation set and picks one (`selection.md`, `winner.txt`). |
| `evaluate.py` | Writes `summary.md` (metrics + inference time), `per_pair.csv`, and `example_1..4.png`. |
| `job.slurm` | Runs the whole project on Rivanna in a single job. |
| `ablation.slurm` | After `job.slurm`: retrains each task's selected variant with 4 input/output band sizes (`--in_frac`, `--out_frac`), picks one on validation, tests it. Results in `runs/res_*`. |

## Upload to Rivanna
On Rivanna, keep the same layout as this folder. `code/` must sit next to the data folders:
```
mlia/
  code/
  BrainMRI-Classification-Registration/
  Registration-GoogleDraw+MNIST/Registration Datasets/{mnist,google_quickdraw}/
```
From PowerShell in the `Final` folder:
```powershell
scp -r code BrainMRI-Classification-Registration Registration-GoogleDraw+MNIST <computing_id>@login.hpc.virginia.edu:~/mlia/
```
You can also drag the folders into the Open OnDemand file browser.

## One-time setup (on Rivanna)
```bash
module load miniforge
conda create -n fnet python=3.11 -y
source activate fnet
pip install torch numpy scipy matplotlib pillow
```

## Run
```bash
cd ~/mlia/code
allocations                        # shows your allocation name
sbatch -A <your_allocation> job.slurm
tail -f slurm-*.out
```
Results:
- `runs/sel_brain/selection.md`, `runs/sel_mnist/selection.md`: validation comparison of the 4 variants (pre-task).
- `runs/sel_brain/<winner>/eval_brain/`, `runs/brain_given_pairs/eval_brain/`: task (a).
- `runs/sel_mnist/<winner>/eval_mnist/`, `runs/sel_mnist/<winner>/eval_quickdraw/`: task (b).

Each `eval_*` folder holds `summary.md` and the 4 example figures.

## Notes
- **Brain data (from the TA).** Training uses `brain_train_image_final.npy`, which has no masks; training is unsupervised, so it doesn't need them. Testing uses `brain_test_image_for_registration.npy` plus `brain_test_label_for_registration.npy`: 40 pairs with 4 labeled structures. In each pair, slice 1 is the fixed image and slice 2 is the moving one. The training pairs use 3 different fixed images, and the test pairs all share 1 fixed image that never appears in training.
- **Brain training pairs.** The main run uses `--random_pairs`, which trains on random brain-to-brain pairs. If you train only on the given pairs, the model memorizes the 3 training fixed images and gets worse on the new test fixed image. In a 3k-step CPU check, test Dice was 0.615 with the given pairs vs 0.670 with random pairs (0.641 before registration). The job runs both so you can put the comparison in your report.
- **Checkpoint selection.** `best.pt` is the checkpoint with the lowest validation MSE, measured on 10% of moving images held out from training. This uses no labels.
- **Image sizes.** Brain images are zero-padded from 100×76 to 112×80 because the model needs H and W divisible by 16. MNIST and QuickDraw are already 64×64.
- **MNIST split.** MNIST is split 80/20 per digit, with a fixed seed. Pairs are always drawn within the same digit or QuickDraw class.
- **Variants.** `--cascades 1` = Fourier-Net+, `--cascades 4` = 4xFourier-Net+, add `--diff` for the Diff- version (velocity + 7 scaling-and-squaring steps). Selection rule: best val Dice (MNIST) or val MSE (brain); a Diff- variant within 2% of the best wins.
- **Inference time.** Seconds per pair at batch 1 (flow + warp), on GPU (10 warm-up + 100 timed runs, synchronized) and on CPU (the job's 4 cores, 50 timed runs).
- **Tuning experiments.** You can vary `--start_channel 8` (4x fewer params; the default 16 matches the paper), `--smth 0.05`, and `--iters`.
