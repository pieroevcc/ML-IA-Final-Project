#!/bin/bash
#SBATCH -J fnet-resolution
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o slurm-%j.out

# Resolution ablation. Run AFTER job.slurm finishes (needs runs/sel_*/winner_flags.txt), from the code/ folder:
#   sbatch -A mlia ablation.slurm
# Each task's selected variant is retrained with 4 input/output band sizes and compared on the VALIDATION set;
# only the winning band size is then evaluated on the test sets.
set -e
module load miniforge
export PATH=$HOME/.conda/envs/fnet/bin:$PATH
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
which python
python fnet.py   # self-check

# "in out" band fractions; 0.5 0.25 is the paper's setting (baseline)
BANDS=("0.5 0.125" "0.5 0.25" "0.5 0.5" "0.25 0.25")
for B in "${BANDS[@]}"; do
  set -- $B
  N=in$1_out$2
  # brain is padded to 128x96 in every run so all band sizes divide and val MSE stays comparable
  python train.py --dataset brain --iters 30000 --random_pairs --pad32 $(cat runs/sel_brain/winner_flags.txt) \
    --in_frac $1 --out_frac $2 --out runs/res_brain/$N
  python train.py --dataset mnist --iters 10000 $(cat runs/sel_mnist/winner_flags.txt) \
    --in_frac $1 --out_frac $2 --out runs/res_mnist/$N
done
python select_variant.py runs/res_brain
python select_variant.py runs/res_mnist
B=$(cat runs/res_brain/winner.txt)
M=$(cat runs/res_mnist/winner.txt)

python evaluate.py --ckpt $B/best.pt --dataset brain
python evaluate.py --ckpt $M/best.pt --dataset mnist
python evaluate.py --ckpt $M/best.pt --dataset quickdraw
