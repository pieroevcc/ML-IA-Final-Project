# Fourier-Net+ (2D) for the MLIA registration project

This is the repo's `2D Fourier-Net+` (github.com/xi-jia/Fourier-Net), adapted to any image size and to batch sizes above 1. The model math and loss (MSE + 0.01·smoothness) are unchanged.

| file | what it does |
|---|---|
| `fnet.py` | Model (all 4 variants), data loaders, metrics (Dice, HD/HD95, det(J)), inference timing. Run `python fnet.py` to self-check. |
| `train.py` | Unsupervised training. `--cascades K --diff` pick the variant. Saves `best.pt` (lowest validation MSE); progress is printed to the Slurm log. |
| `select_variant.py` | Pre-task: compares the trained variants on the validation set, appends the table to `runs/output.txt`, and writes the selected run's folder to `winner.txt` so `job.slurm` knows what to evaluate. |
| `evaluate.py` | Appends before/after test results to `runs/output.txt`, and writes `per_pair.csv` and `example_1..4.png`. |
| `job.slurm` | Runs the whole project on Rivanna in a single job: self-check → train the 4 variants per task → select one on validation → evaluate on the test sets. |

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
- `runs/output.txt`: all main numbers in one file, in order: variant selection (brain, MNIST), task (a) brain test, task (b) MNIST test and QuickDraw.
- `runs/figures/`: the 8 example figures used in the report.
- `runs/sel_brain/<winner>/eval_brain/`: task (a) figures and per-pair metrics.
- `runs/sel_mnist/<winner>/eval_mnist/`, `runs/sel_mnist/<winner>/eval_quickdraw/`: task (b) figures and per-pair metrics.

## Notes
- **Brain data (from the TA).** Training uses `brain_train_image_final.npy`, which has no masks; training is unsupervised, so it doesn't need them. Testing uses `brain_test_image_for_registration.npy` plus `brain_test_label_for_registration.npy`: 40 pairs with 4 labeled structures. In each pair, slice 1 is the fixed image and slice 2 is the moving one. The training pairs use 3 different fixed images, and the test pairs all share 1 fixed image that never appears in training.
- **Brain training pairs.** Brain always trains on random brain-to-brain pairs. The 3 fixed templates in the training file are meant for the classification project; training only on them makes the model memorize them and fail on the new test template.
