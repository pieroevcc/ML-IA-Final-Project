# MLIA Final Project: Fourier-Net+ registration

Team: Piero Evangelista, Sidharth Dusanapudi, Ashish Sunkurapalli, Vikhyaath Ale

We train the 2D Fourier-Net+ of Jia et al. (arXiv:2307.02997, code: github.com/xi-jia/Fourier-Net) on brain MRI (task a) and on MNIST, then test it on unseen Google QuickDraw sketches (task b).

## Contents
```
README.md                     this file
report.pdf                    final report
code/
  fnet.py                     model (all 4 variants), data loaders, metrics, timing; `python fnet.py` self-checks
  train.py                    unsupervised training of one variant; saves best.pt by validation MSE
  select_variant.py           picks one variant per task on the validation set; writes winner.txt
  evaluate.py                 test metrics, per_pair.csv and 4 example figures for one checkpoint
  test.slurm                  TESTING ONLY: self-check + evaluation with the trained checkpoints
  job.slurm                   FULL PIPELINE: self-check, train 8 models, select, evaluate
  runs/
    output.txt                our results: variant selection, task (a) and task (b) tables
    sel_brain/, sel_mnist/    trained checkpoints of the 4 variants per task, winner.txt, test outputs
BrainMRI-Classification-Registration/   provided brain TEST files (40 pairs with masks)
Registration-GoogleDraw+MNIST/          provided MNIST and Google QuickDraw images
```
The selected model is 4xFourier-Net+ for both tasks: `code/runs/sel_brain/cascades4/best.pt` and `code/runs/sel_mnist/cascades4/best.pt`.

## Setup on Rivanna (one time)
Keep this folder's layout: `code/` must sit next to the two data folders.
```bash
module load miniforge
conda create -n fnet python=3.11 -y
source activate fnet
pip install torch numpy scipy matplotlib pillow
```
Tested with torch 2.12, numpy 2.4, scipy 1.17, pillow 12.2, matplotlib 3.11.

## Run the tests
```bash
cd code
allocations                          # shows your allocation name
sbatch -A <allocation> test.slurm
tail -f test-*.out
```
The job prints `fnet self-check OK`, then the before/after tables for the brain test set, the MNIST test set and QuickDraw. They are also appended to `runs/output.txt`, below our original results, and should match them relatively close. Each evaluation also rewrites `per_pair.csv` and `example_1..4.png` in `runs/sel_*/cascades4/eval_*/`.

Without Slurm, the same tests run from `code/` on any machine, on GPU or CPU:
```bash
python fnet.py
python evaluate.py --ckpt runs/sel_brain/cascades4/best.pt --dataset brain
python evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset mnist
python evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset quickdraw
```
Each command prints the path of its 4 example figures and, on a machine with a screen, opens them in the default image viewer. Inside a Slurm job they are only saved.

## Rerun the model selection
The 4 trained variants per task are in `runs/sel_brain/` and `runs/sel_mnist/`, and each checkpoint stores its validation scores, so selection needs no retraining or training data. From `code/`:
```bash
python select_variant.py runs/sel_brain
python select_variant.py runs/sel_mnist
```
Each command prints the validation table, applies the rule from the report, appends the table to `runs/output.txt` and rewrites `winner.txt`; both should select 4xFourier-Net+. It also re-times every variant, so run it on a GPU node for GPU times; on a CPU-only machine the GPU column is `nan`.

## Notes
- Brain test pairs: slice 1 of each pair is the fixed image and slice 2 the moving image; all 40 share one fixed template that never appears in training. Images are zero-padded from 100x76 to 112x80.
- MNIST and QuickDraw have no masks, so foregrounds thresholded at intensity 0.5 serve as segmentations.
- Our timings were measured on an NVIDIA GeForce RTX 3090 and 4 threads of an AMD EPYC 7302; other hardware gives different times but the same accuracy.
