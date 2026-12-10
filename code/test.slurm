#!/bin/bash
#SBATCH -J fourier-net-plus-test
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx3090:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o test-%j.out

# Test only, with the trained checkpoints in runs/. Run from the code/ folder:  sbatch -A <allocation> test.slurm
set -e
module load miniforge
export PATH=$HOME/.conda/envs/fnet/bin:$PATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 1. Sanity check: model, warping and metrics on toy inputs
python fnet.py

# 2. Evaluate the selected models on the test sets
B=$(cat runs/sel_brain/winner.txt)
M=$(cat runs/sel_mnist/winner.txt)
python evaluate.py --ckpt $B/best.pt --dataset brain       # task (a)
python evaluate.py --ckpt $M/best.pt --dataset mnist       # task (b), seen domain
python evaluate.py --ckpt $M/best.pt --dataset quickdraw   # task (b), unseen domain
