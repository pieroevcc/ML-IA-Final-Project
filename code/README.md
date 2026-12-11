# Fourier-Net+ training and evaluation

See the [main README](../README.md#run-inference-locally) for the data layout and local macOS and Windows commands. From a GitHub checkout, `code/` and `runs/` are both at the repository root. The inference commands use the two selected checkpoints from the team's primary run in `runs/`.

| File | Purpose |
| --- | --- |
| `fnet.py` | Model, loaders, warping, metrics, and a synthetic self-check |
| `evaluate.py` | Evaluate one checkpoint and save metrics and figures |
| `test.slurm` | Evaluate the selected checkpoints on Rivanna |
| `train.py` | Train one model variant |
| `select_variant.py` | Compare checkpoints using validation scores |
| `job.slurm` | Train, select, and evaluate all variants |

## Run inference on Rivanna

Extract the project ZIP on Rivanna and add the course test datasets using the [layout in the main README](../README.md#get-the-repository-and-data). Submit from the directory containing `Image_Analysis_Final_Report.pdf`, `code/`, and `runs/`.

Create the `fnet` environment once if needed:

```sh
module load miniforge
conda create -y -n fnet python=3.11 pip
conda run -n fnet python -m pip install torch numpy scipy matplotlib pillow
```

Use your allocation name in place of `YOUR_ALLOCATION`:

```sh
allocations
sbatch -A YOUR_ALLOCATION code/test.slurm
```

The job prints its ID. Replace `JOB_ID` with that number to check the log and generated results:

```sh
tail -f test-JOB_ID.out
ls inference-results/rivanna-JOB_ID/
```

The job evaluates MRI, MNIST, and QuickDraw. The log includes the synthetic self-check and before-and-after metrics. Each dataset has a summary, per-pair CSV, and four registration figures in its own subfolder.

## Training and model selection

`job.slurm` is the original full pipeline. From the repository root, run `cd code` and submit `sbatch -A YOUR_ALLOCATION job.slurm` if you want to retrain. For MRI training, also place `brain_train_image_final.npy` in the MRI directory. This training job creates `code/runs/` and replaces prior outputs in that location. The checkpoints and report in the repository root are the reference artifacts for inference.

To rerun model selection on a copy of a run, pass the copied `sel_brain/` or `sel_mnist/` directory to `select_variant.py`. This command updates its `winner.txt` and appends the validation table to the working directory's `runs/output.txt`. Model selection uses saved validation scores and is separate from test evaluation.
