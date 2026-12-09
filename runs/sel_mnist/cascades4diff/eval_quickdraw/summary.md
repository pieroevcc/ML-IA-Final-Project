# quickdraw | Diff-4xFourier-Net+ | ckpt runs/sel_mnist/cascades4diff/best.pt | 500 pairs | masks: thresholded foreground (>0.5)

Inference (s/pair, batch 1, flow + warp): GPU 0.0091, CPU 0.0103 (GPU = NVIDIA A100-SXM4-40GB, CPU = AMD EPYC 7742 64-Core Processor, 4 threads), 1,201,908 params

| metric | mean | std |
|---|---|---|
| dice_before | 0.3445 | 0.1346 |
| dice | 0.7709 | 0.0918 |
| hd_before | 10.2322 | 4.5356 |
| hd | 5.9950 | 4.5306 |
| hd95_before | 6.9247 | 2.8280 |
| hd95 | 2.6389 | 2.3093 |
| neg_jac_pct | 0.0079 | 0.0417 |
| mse_before | 0.0980 | 0.0276 |
| mse | 0.0202 | 0.0143 |
