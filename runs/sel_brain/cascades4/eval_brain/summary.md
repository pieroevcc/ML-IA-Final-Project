# brain | 4xFourier-Net+ | ckpt runs/sel_brain/cascades4/best.pt | 40 pairs | masks: ground-truth masks

Inference (s/pair, batch 1, flow + warp): GPU 0.0059, CPU 0.0115 (GPU = NVIDIA A100-SXM4-40GB, CPU = AMD EPYC 7742 64-Core Processor, 4 threads), 1,201,908 params

| metric | mean | std |
|---|---|---|
| dice_before | 0.6413 | 0.0533 |
| dice | 0.7619 | 0.0203 |
| hd_before | 4.7533 | 0.8235 |
| hd | 4.1499 | 0.7898 |
| hd95_before | 2.5241 | 0.4521 |
| hd95 | 1.7247 | 0.5041 |
| dice_label1 | 0.5640 | 0.0341 |
| dice_label2 | 0.8154 | 0.0271 |
| dice_label3 | 0.7802 | 0.0153 |
| dice_label4 | 0.8879 | 0.0266 |
| neg_jac_pct | 0.0820 | 0.1266 |
| mse_before | 0.0333 | 0.0056 |
| mse | 0.0130 | 0.0015 |
