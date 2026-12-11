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
- The [testing and training instructions](code/README.md) describe how to arrange the original course datasets and checkpoints for Rivanna.

## Build the report

Run these commands from the repository root with pdfLaTeX installed. The eight PNGs in the figures directory are the only external inputs.

```sh
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
pdflatex -halt-on-error Image_Analysis_Final_Report.tex
```
