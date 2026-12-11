#!/bin/bash
#SBATCH -J fourier-net-plus-test
#SBATCH -p gpu
#SBATCH --gres=gpu:rtx3090:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o test-%j.out

# From the repository root: sbatch -A YOUR_ALLOCATION code/test.slurm
set -euo pipefail

submit_dir="$SLURM_SUBMIT_DIR"
if [[ -f "$submit_dir/code/evaluate.py" ]]; then
    code_dir="$submit_dir/code"
    runs_dir="$submit_dir/runs"
elif [[ -f "$submit_dir/evaluate.py" ]]; then
    code_dir="$submit_dir"
    runs_dir="$submit_dir/../runs"
    # Also support the original course submission layout.
    if [[ -f "$submit_dir/runs/sel_brain/winner.txt" ]]; then
        runs_dir="$submit_dir/runs"
    fi
else
    echo "Submit from the repository root or its code directory." >&2
    exit 1
fi
for task in brain mnist; do
    if [[ ! -f "$runs_dir/sel_$task/winner.txt" ]]; then
        echo "Missing checkpoint selection file in $runs_dir/sel_$task" >&2
        exit 1
    fi
done

module load miniforge
export PATH="$HOME/.conda/envs/fnet/bin:$PATH"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# The winner files contain paths relative to the training working directory.
# Reuse their variant names so either repository layout works.
brain_variant=$(basename "$(cat "$runs_dir/sel_brain/winner.txt")")
mnist_variant=$(basename "$(cat "$runs_dir/sel_mnist/winner.txt")")
brain_ckpt="$runs_dir/sel_brain/$brain_variant/best.pt"
mnist_ckpt="$runs_dir/sel_mnist/$mnist_variant/best.pt"
out="$submit_dir/inference-results/rivanna-$SLURM_JOB_ID"

python "$code_dir/fnet.py"
python "$code_dir/evaluate.py" --ckpt "$brain_ckpt" --dataset brain --output-dir "$out/brain" --no-show
python "$code_dir/evaluate.py" --ckpt "$mnist_ckpt" --dataset mnist --output-dir "$out/mnist" --no-show
python "$code_dir/evaluate.py" --ckpt "$mnist_ckpt" --dataset quickdraw --output-dir "$out/quickdraw" --no-show
