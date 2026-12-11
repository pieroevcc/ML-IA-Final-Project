# Fourier-Net+ for 2D image registration

[Final report (PDF)](Image_Analysis_Final_Report.pdf) · [LaTeX source](Image_Analysis_Final_Report.tex) · [Report figures](figures/) · [Training and evaluation code](code/)

The report uses the team's primary RTX 3090 run on Rivanna. The [evaluation tables](runs/output.txt), per-pair scores, and selected checkpoints are in [runs](runs/).

| Test set | Pairs | Mean Dice before | Mean Dice after | Mean folding | Per-pair scores and examples |
| --- | ---: | ---: | ---: | ---: | --- |
| Brain MRI | 40 | 0.641 | 0.789 | 0.150% | [MRI](runs/sel_brain/cascades4/eval_brain/) |
| MNIST | 114 | 0.646 | 0.874 | 0.591% | [MNIST](runs/sel_mnist/cascades4/eval_mnist/) |
| QuickDraw | 500 | 0.344 | 0.741 | 0.882% | [QuickDraw](runs/sel_mnist/cascades4/eval_quickdraw/) |

## Experiment records

- The report and the archived tables give inference times in seconds per pair.
- Both tasks selected the four-stage Fourier-Net+ model. The selected checkpoints are available for [MRI](runs/sel_brain/cascades4/best.pt) and [MNIST](runs/sel_mnist/cascades4/best.pt). QuickDraw uses the MNIST checkpoint without fine-tuning.
- The report shows four MRI examples, MNIST examples 1 and 2, and QuickDraw examples 1 and 3. All twelve examples are available in the evaluation directories linked above.
- The [independent RTX 3090 rerun](results/rtx3090/) includes its own [metrics](results/rtx3090/runs/output.txt) and [training log](results/rtx3090/training-24233499.log).
- The [Rivanna testing and training instructions](code/README.md) describe how to arrange the original course datasets and checkpoints for Rivanna.

## Run inference locally

You need Git (or the repository ZIP), Python 3.11 or 3.12, and the two course datasets below. The saved checkpoints are included. A CPU is sufficient. The commands run the test pipeline with the saved weights.

### Get the repository and data

Clone the repository, then open a terminal at its root. If you downloaded a ZIP, extract it and open a terminal in the extracted folder that contains this README.

```sh
git clone https://github.com/pieroevcc/ML-IA-Final-Project.git
cd ML-IA-Final-Project
```

Extract the course ZIPs and arrange the data alongside the existing `code/` and `runs/` directories:

- From `BrainMRI-Classification-Registration_updated.zip`, copy the two `*_for_registration.npy` files into `BrainMRI-Classification-Registration/`. This folder name omits `_updated`.
- From `Registration-GoogleDraw+MNIST.zip`, move the extracted `Registration Datasets/` folder into a folder named `Registration-GoogleDraw+MNIST/`. Leave the digit and sketch subfolders intact.

```text
ML-IA-Final-Project/
  README.md
  Image_Analysis_Final_Report.pdf
  code/
    evaluate.py
    fnet.py
  runs/
    sel_brain/cascades4/best.pt
    sel_mnist/cascades4/best.pt
  BrainMRI-Classification-Registration/
    brain_test_image_for_registration.npy
    brain_test_label_for_registration.npy
  Registration-GoogleDraw+MNIST/
    Registration Datasets/
      mnist/
      google_quickdraw/
```

### macOS Terminal

Run from the repository root. These commands use the virtual environment directly.

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install torch numpy scipy matplotlib pillow
./.venv/bin/python code/evaluate.py --ckpt runs/sel_brain/cascades4/best.pt --dataset brain --output-dir inference-results/brain --no-show
./.venv/bin/python code/evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset mnist --output-dir inference-results/mnist --no-show
./.venv/bin/python code/evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset quickdraw --output-dir inference-results/quickdraw --no-show
```

To open the first MRI figure, run `open inference-results/brain/example_1.png`.

### Windows PowerShell

Run from the repository root with 64-bit Python. The commands call the virtual environment's interpreter directly, so PowerShell script activation is unnecessary. If the `py` launcher is unavailable, use `python -m venv .venv` with your Python 3.11 or 3.12 installation. The [PyTorch installation page](https://pytorch.org/get-started/locally/) lists the current Windows requirements.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib pillow
& .\.venv\Scripts\python.exe code/evaluate.py --ckpt runs/sel_brain/cascades4/best.pt --dataset brain --output-dir inference-results/brain --no-show
& .\.venv\Scripts\python.exe code/evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset mnist --output-dir inference-results/mnist --no-show
& .\.venv\Scripts\python.exe code/evaluate.py --ckpt runs/sel_mnist/cascades4/best.pt --dataset quickdraw --output-dir inference-results/quickdraw --no-show
```

Use `py -3.11` on the first line if you installed Python 3.11. To open the first MRI figure, run `Invoke-Item .\inference-results\brain\example_1.png`.

### Read the results

Each command prints before-and-after metrics and writes `summary.txt`, `per_pair.csv`, and four `example_*.png` files in that dataset's folder under `inference-results/`. The archived results and checkpoints in `runs/` stay intact during these commands. Repeat evaluations update the corresponding `inference-results/` folder. Remove `--no-show` to let the script open the generated figures automatically.

Expect 40 MRI pairs, 114 MNIST pairs, and 500 QuickDraw pairs, with mean Dice close to 0.789, 0.874, and 0.741. QuickDraw uses the same checkpoint as MNIST. CPU timings vary by machine and the GPU timing field shows `nan` when CUDA is unavailable. Small rounding differences can occur across platforms.

## Canvas submission

The repository ZIP includes the compiled report, runnable code, primary checkpoints, and result figures. Download the ZIP from [GitHub](https://github.com/pieroevcc/ML-IA-Final-Project/archive/refs/heads/main.zip). The testing data come from the original course ZIPs and can be installed using the layout above. See [Rivanna testing](code/README.md#run-inference-on-rivanna) for the Slurm commands.


## Build the report

Run these commands from the repository root with pdfLaTeX installed. The eight PNGs in the figures directory are the only external inputs.

```sh
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
```
