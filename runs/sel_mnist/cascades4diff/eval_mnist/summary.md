# mnist | Diff-4xFourier-Net+ | ckpt runs/sel_mnist/cascades4diff/best.pt | 114 pairs | masks: thresholded foreground (>0.5)

Inference (s/pair, batch 1, flow + warp): GPU 0.0092, CPU 0.0106 (GPU = NVIDIA A100-SXM4-40GB, CPU = AMD EPYC 7742 64-Core Processor, 4 threads), 1,201,908 params

| metric | mean | std |
|---|---|---|
| dice_before | 0.6460 | 0.1689 |
| dice | 0.8779 | 0.0658 |
| hd_before | 7.8903 | 3.9656 |
| hd | 4.2368 | 2.7477 |
| hd95_before | 5.3403 | 2.8907 |
| hd95 | 2.0176 | 1.3651 |
| neg_jac_pct | 0.0019 | 0.0086 |
| mse_before | 0.0510 | 0.0325 |
| mse | 0.0095 | 0.0088 |
