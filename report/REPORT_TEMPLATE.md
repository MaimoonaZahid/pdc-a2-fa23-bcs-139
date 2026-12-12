# FA23-BCS-139: PDC Assignment 2 Report
MAIMOONA ZAHID · CSC334 Parallel and Distributed Computing · BCS-7

> Export as **FA23-BCS-139.pdf** (at most 6 pages, **at least 8 screenshots**). Keep these five headings exactly.
> Replace every `[SCREENSHOT n]` and `<...>` value with your own.

## Architecture
![architecture](architecture.png)

A push to GitHub triggers Jenkins through a webhook. Jenkins uploads the batch to a private Kaggle dataset and starts the `train.py` kernel on GPU T4 x2. The kernel uses PyTorch DDP: one process per GPU, with gradients all-reduced over NCCL. Jenkins then downloads `model.pt` and `metrics.json` and compares the new accuracy with what the live app reports. A better model is built into a Docker image, pushed to Docker Hub as `:build-N` and `:latest`, and redeployed on the VM; a model that is not better is rejected.

- Model: ResNet-50 (ImageNet weights), 224×224, mixed precision, SGD + cosine LR, label smoothing 0.1
- First run: 18 epochs on train.txt (70,700 images). Test top-1 accuracy on test.txt (20,200 images): **<0.xxxx>**
- `[SCREENSHOT 1]` `/accuracy` response in a browser or curl
- `[SCREENSHOT 2]` Docker Hub repository showing tags `latest` and `build-N`

## Jenkins
- `[SCREENSHOT 3]` Source Code Management (Git repo + branch)
- `[SCREENSHOT 4]` Build Triggers: GitHub hook trigger for GITScm polling (+ GitHub webhook page with a green tick)
- `[SCREENSHOT 5]` Build Environment: credentials bindings (Kaggle, Docker Hub) + Execute shell step
- `[SCREENSHOT 6]` Security: "Logged-in users can do anything" + "Allow anonymous read access"

Shell script (`jenkins/build.sh`, called by the Execute shell step): paste the file here, or its key steps 1–5.

## Dockerfile
Paste `Dockerfile` and `kaggle/kernel-metadata.json`.

## Console log
`[SCREENSHOT 7]` Jenkins build list / build page.
Paste the console output of one complete build. It should show the batch detection, `datasets version`, `kernels push --accelerator`, the status polling, the Kaggle log with `GPU count: 2`, the gate line, and `model deployed` / `model rejected`.

`[SCREENSHOT 8]` Kaggle kernel log showing `GPU count: 2` and the nvidia-smi listing of 2 × Tesla T4.

## Speedup
| Measurement | Value |
|---|---|
| 1 epoch on 1 GPU (`benchmark.epoch_time_1gpu_s`) | <s> |
| 1 epoch on 2 GPUs (`benchmark.epoch_time_2gpu_s`, median epoch) | <s> |
| Speedup (1-GPU / 2-GPU) | <x.xx>× (efficiency = speedup / 2 = <..%>) |
| First training run: train_minutes / whole Kaggle run | <min> / <min> |
| Retrain: train minutes / whole Kaggle run (`retrain.*`) | <min> / <min> |

All values are in `metrics.json` (`GET /metrics` on the app).

Discussion points: the speedup is below 2× because of the per-step gradient all-reduce over PCIe (no NVLink on T4), and because JPEG decoding and augmentation run on only 4 shared Kaggle CPU cores, which feed both GPUs. A retrain is much shorter than the first run because it processes about 31k images × 5 epochs (≈155k samples) instead of 70.7k × 18 (≈1.27M samples), and it starts from an already converged model.
