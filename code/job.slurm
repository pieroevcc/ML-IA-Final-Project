#!/bin/bash
#SBATCH -J fourier-net-plus
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx3090:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%j.out

# Run from the code/ folder:  sbatch -A mlia job.slurm
set -e
module load miniforge
export PATH=$HOME/.conda/envs/fnet/bin:$PATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# 1. Sanity check: model, warping and metrics on toy inputs
python fnet.py
mkdir -p runs && rm -f runs/output.txt

# 2. Train the 4 Fourier-Net+ variants per task on the training split
VARIANTS=("--cascades 1" "--cascades 1 --diff" "--cascades 4" "--cascades 4 --diff")
for V in "${VARIANTS[@]}"; do
  N=$(echo "$V" | tr -d ' -')
  python train.py --dataset brain --iters 30000 $V --out runs/sel_brain/$N
  python train.py --dataset mnist --iters 10000 $V --out runs/sel_mnist/$N
done

# 3. Select one variant per task on the VALIDATION set only
python select_variant.py runs/sel_brain
python select_variant.py runs/sel_mnist
B=$(cat runs/sel_brain/winner.txt)
M=$(cat runs/sel_mnist/winner.txt)

# 4. Evaluate the selected models on the test sets
python evaluate.py --ckpt $B/best.pt --dataset brain       # task (a)
python evaluate.py --ckpt $M/best.pt --dataset mnist       # task (b), seen domain
python evaluate.py --ckpt $M/best.pt --dataset quickdraw   # task (b), unseen domain

# 5. Collect the 8 report figures
mkdir -p runs/figures
for i in 1 2 3 4; do cp $B/eval_brain/example_$i.png runs/figures/brain_ex$i.png; done
cp $M/eval_mnist/example_1.png runs/figures/mnist_ex1.png
cp $M/eval_mnist/example_2.png runs/figures/mnist_ex2.png
cp $M/eval_quickdraw/example_1.png runs/figures/quickdraw_ex1.png
cp $M/eval_quickdraw/example_3.png runs/figures/quickdraw_ex2.png
