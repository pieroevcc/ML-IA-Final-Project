# Variant selection on the validation set (runs/sel_brain)

Primary metric: val MSE (lower is better); a Diff- variant within 2% of the best is preferred. Inference = seconds per pair, batch 1, GPU = NVIDIA A100-SXM4-40GB, CPU = AMD EPYC 7742 64-Core Processor, 4 threads.

| variant | params | val MSE | val Dice | val %|J|<0 | GPU (s) | CPU (s) | best step |
|---|---|---|---|---|---|---|---|
| Fourier-Net+ | 300,477 | 0.01120 | nan | 1.134 | 0.0015 | 0.0028 | 30000 |
| Diff-Fourier-Net+ | 300,477 | 0.01147 | nan | 0.000 | 0.0022 | 0.0039 | 30000 |
| **4xFourier-Net+** | 1,201,908 | 0.00625 | nan | 0.814 | 0.0060 | 0.0114 | 30000 |
| Diff-4xFourier-Net+ | 1,201,908 | 0.00667 | nan | 0.001 | 0.0088 | 0.0154 | 30000 |

Selected: **4xFourier-Net+** (runs/sel_brain/cascades4)
