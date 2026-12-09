# Variant selection on the validation set (runs/sel_mnist)

Primary metric: val Dice (higher is better); a Diff- variant within 2% of the best is preferred. Inference = seconds per pair, batch 1, GPU = NVIDIA A100-SXM4-40GB, CPU = AMD EPYC 7742 64-Core Processor, 4 threads.

| variant | params | val MSE | val Dice | val %|J|<0 | GPU (s) | CPU (s) | best step |
|---|---|---|---|---|---|---|---|
| Fourier-Net+ | 300,477 | 0.01243 | 0.8591 | 1.464 | 0.0015 | 0.0020 | 10000 |
| Diff-Fourier-Net+ | 300,477 | 0.01162 | 0.8609 | 0.001 | 0.0022 | 0.0025 | 10000 |
| 4xFourier-Net+ | 1,201,908 | 0.00468 | 0.9131 | 0.368 | 0.0059 | 0.0072 | 10000 |
| **Diff-4xFourier-Net+** | 1,201,908 | 0.00494 | 0.9125 | 0.003 | 0.0089 | 0.0097 | 10000 |

Selected: **Diff-4xFourier-Net+** (runs/sel_mnist/cascades4diff)
