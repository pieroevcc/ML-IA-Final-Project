#!/bin/bash
#SBATCH -J fourier-net-plus
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1   # same GPU type as the paper; pinned so timings are reproducible
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%j.out

# Run from the code/ folder:  sbatch -A mlia job.slurm
set -e
module load miniforge
export PATH=$HOME/.conda/envs/fnet/bin:$PATH   # ponytail: use the fnet env's python directly; `source activate` was unreliable in batch jobs
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK   # CPU inference timing uses the 4 cores Slurm gave the job
which python

python fnet.py   # self-check

# Pre-task: train the 4 Fourier-Net+ variants per task, pick one on the VALIDATION set only (select_variant.py)
VARIANTS=("--cascades 1" "--cascades 1 --diff" "--cascades 4" "--cascades 4 --diff")
for V in "${VARIANTS[@]}"; do
  N=$(echo "$V" | tr -d ' -')   # e.g. cascades4diff
  python train.py --dataset brain --iters 30000 --random_pairs $V --out runs/sel_brain/$N
  python train.py --dataset mnist --iters 10000 $V --out runs/sel_mnist/$N
done
python select_variant.py runs/sel_brain
python select_variant.py runs/sel_mnist
B=$(cat runs/sel_brain/winner.txt)
M=$(cat runs/sel_mnist/winner.txt)

# (a) brain MRI: test the selected variant; comparison = same variant trained only on the TA's given pairs
python evaluate.py --ckpt $B/best.pt --dataset brain
python train.py --dataset brain --iters 30000 $(cat runs/sel_brain/winner_flags.txt) --out runs/brain_given_pairs
python evaluate.py --ckpt runs/brain_given_pairs/best.pt --dataset brain

# (b) selected MNIST variant on MNIST test (seen domain) and QuickDraw (unseen domain)
python evaluate.py --ckpt $M/best.pt --dataset mnist
python evaluate.py --ckpt $M/best.pt --dataset quickdraw
