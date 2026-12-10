# Fourier-Net+ for 2D image registration

[Final report (PDF)](Image_Analysis_Final_Report.pdf) · [LaTeX source](Image_Analysis_Final_Report.tex) · [Report figures](figures/) · [Training and evaluation code](code/)

The report uses the [RTX 3090 experiment](results/rtx3090/) trained on Rivanna with [this code revision](https://github.com/pieroevcc/ML-IA-Final-Project/tree/f3e06abdb513fc03795a7999c642d206abb3da24/code). The original [runs directory](runs/) contains earlier experiments. Use the files linked below to check the report.

| Test set | Pairs | Mean Dice before | Mean Dice after | Mean folding | Per-pair scores and examples |
| --- | ---: | ---: | ---: | ---: | --- |
| Brain MRI | 40 | 0.641 | 0.787 | 0.110% | [MRI](results/rtx3090/runs/sel_brain/cascades4/eval_brain/) |
| MNIST | 114 | 0.646 | 0.867 | 0.503% | [MNIST](results/rtx3090/runs/sel_mnist/cascades4/eval_mnist/) |
| QuickDraw | 500 | 0.344 | 0.751 | 0.722% | [QuickDraw](results/rtx3090/runs/sel_mnist/cascades4/eval_quickdraw/) |

## Experiment records

- The [selection and test tables](results/rtx3090/runs/output.txt) give inference times in seconds per pair. The report converts them to milliseconds.
- The [training log](results/rtx3090/training-24233499.log) records all eight runs. MRI validation Dice is unavailable because the training file has no segmentation masks.
- Each of the four variants under [MRI](results/rtx3090/runs/sel_brain/) and [MNIST](results/rtx3090/runs/sel_mnist/) has its own best checkpoint. The selected four-stage models reached their lowest validation MSE at step 30,000 for MRI and 9,000 for MNIST. QuickDraw uses the MNIST checkpoint unchanged.
- The paths in both winner files are relative to [the experiment directory](results/rtx3090/). The report uses all four MRI examples, MNIST examples 1 and 2, and QuickDraw examples 1 and 3. All twelve generated examples are in the evaluation directories.
- The original course datasets are required to rerun the [training and evaluation pipeline](code/README.md). The report and archived metrics can be read without them. The experiment used one RTX 3090, four CPU threads and the UVA PyTorch 2.9.0 container. The scheduler defaults in the general job script differ from this allocation.

## Build the report

Run these commands from the repository root with pdfLaTeX installed. The eight PNGs in the figures directory are the only external inputs.

```sh
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
```
