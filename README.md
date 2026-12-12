# PDC Assignment 2: Food-101 multi-GPU training, containerized serving and Jenkins retraining

**Student:** MAIMOONA ZAHID, FA23-BCS-139
**Repos:** GitHub `pdc-a2-fa23-bcs-139`, Docker Hub `fa23-bcs-139-food101`

The classifier is an ImageNet-pretrained ResNet-50, fine-tuned on Food-101 on a Kaggle notebook with 2 T4 GPUs using PyTorch DistributedDataParallel (DDP). It is served by FastAPI from a Docker container on a cloud VM. Every push of a data batch makes Jenkins retrain the model on Kaggle, compare its accuracy with the running app, and redeploy only if the new model is better.

```
config/FA23-BCS-139.json   personal split config (seed 584383146)
split.py                   Appendix A, unchanged
data/                      data batches (image_id,label). The grader pushes data/batch_01.csv here
kaggle/train.py            Kaggle script kernel: first run / retrain, DDP on 2 GPUs, test eval
kaggle/kernel-metadata.json
app/main.py                FastAPI: GET /accuracy, POST /predict (+ /health, /metrics)
Dockerfile
jenkins/build.sh           the Jenkins "Execute shell" build step
jenkins/lib.sh             helpers (Kaggle polling, Docker deploy)
jenkins/pipeline.env       non-secret settings
scripts/setup_vm.sh        installs Docker, Jenkins and Kaggle CLI on Ubuntu
scripts/configure.sh       fills in your Kaggle and Docker Hub usernames
scripts/bootstrap.sh       Part I: first training run, checkpoint, image :build-0 and :latest, container
scripts/make_test_batch.py builds a self-test batch from train.txt
scripts/check_app.py       grader-style check (/accuracy + 200 /predict calls)
report/                    architecture diagram + report template
```

## How it works

**Split.** `train.py` contains the same `split()` function as `split.py` and runs it inside the kernel with seed 584383146, so train/test are identical to the grader's split: 70,700 train and 20,200 test. The reserved 10% is never read. Images are read directly from the `dansbecker/food-101` Kaggle dataset; only image IDs ever leave Kaggle.

**Parallel training.** The kernel forks one process per GPU. Each process holds a model replica and a `DistributedSampler` shard of the data. Gradients are all-reduced over NCCL during `backward()`, giving an effective global batch of 2 × 96. Mixed precision (fp16 autocast) and channels-last are used to speed up the T4s. Test evaluation is sharded across both GPUs too, and the correct/total counts are all-reduced.

**First run** (the checkpoint dataset has no `model.pt`):
1. One epoch is timed on 1 GPU (a benchmark, not counted in the training time).
2. 18 epochs on 2 GPUs: SGD with Nesterov momentum, LR 0.03 with 1-epoch warmup then cosine decay, label smoothing 0.1.
3. The model is evaluated on test.txt.
4. `metrics.json` gets `gpus=2`, `train_minutes`, and the 1-GPU and 2-GPU epoch times plus the speedup.

**Retrain** (`model.pt` exists):
1. Load the checkpoint.
2. Train 5 epochs (LR 0.003) on the batch rows, with the class taken from the `label` column, plus 30,000 random train.txt images.
3. Evaluate on test.txt.
4. `gpus` and `train_minutes` are copied unchanged from the first run. `trained_on_batch` is set to the batch name and `model_version` to `build-<BUILD_NUMBER>`. Jenkins passes the build number via `build_info.json` in the batch dataset.

**Gate.** Jenkins compares the new accuracy with `curl $APP_URL/accuracy` (0 if the app is down).
- **Better:** build the image and push `:build-N` and `:latest`, replace the container, verify the app now serves `build-N`, upload the new checkpoint version, then print `model deployed`.
- **Not better:** print `model rejected` and exit successfully, with nothing changed.
- A safety check fails the build if the downloaded `metrics.json` comes from an older Kaggle run.

---

## Step-by-step setup

### 0. Accounts (do this first)
1. **Kaggle.** Phone-verify your account (needed for GPU and internet). Then go to *Settings → API → Create New Token*, which downloads `kaggle.json` containing `username` and `key`.
2. **Docker Hub.** Create a **public** repository `fa23-bcs-139-food101`. Under *Account settings → Personal access tokens*, create a token with Read & Write scope.
3. **GitHub.** Create the repo `pdc-a2-fa23-bcs-139` and push this folder to it. Under *Settings → Collaborators*, add `qasimalik@gmail.com`.

### 1. VM
AWS EC2, Ubuntu 24.04, **t3.medium (4 GB)**, 30 GB disk. In the security group, open inbound **22, 8080 (Jenkins) and 8000 (app)**. Then on the VM:
```bash
git clone https://github.com/<you>/pdc-a2-fa23-bcs-139.git && cd pdc-a2-fa23-bcs-139
sudo bash scripts/setup_vm.sh            # Docker, Jenkins, Kaggle CLI, 2 GB swap
bash scripts/configure.sh <kaggle_username> <dockerhub_username>
git commit -am "configure usernames" && git push
```
Then log out and back in so your user is in the `docker` group.

### 2. Part I: first training and deployment (about 1.5 h; run inside `tmux`)
```bash
kaggle kernels push --help | grep -A3 accelerator    # confirm the T4 value; edit KAGGLE_ACCELERATOR in jenkins/pipeline.env if needed
export KAGGLE_USERNAME=<username> KAGGLE_KEY=<key> DOCKERHUB_TOKEN=<token>
tmux new -s boot
bash scripts/bootstrap.sh
```
The script:
- creates the private datasets `fa23-bcs-139-batches` and `fa23-bcs-139-checkpoint`;
- runs `train.py` on Kaggle with T4 x2;
- downloads `model.pt` and `metrics.json`;
- uploads them as the checkpoint;
- pushes `:build-0` and `:latest`;
- starts the container on port 8000.

Then check:
- The Kaggle log contains `GPU count: 2`.
- `metrics.json` has `"gpus": 2` and `train_minutes` between 30 and 90. If training was faster than 30 min, raise `EPOCHS_FIRST` (maximum 20) and run again.
- `curl http://localhost:8000/accuracy` returns the JSON.

Commit the generated `train.txt` and `test.txt` if you like; they are useful for self-tests.

### 3. Jenkins (Part II)
Open `http://<vm-ip>:8080`, unlock it with the password printed by `setup_vm.sh`, and install the suggested plugins (these include Git, GitHub and Credentials Binding).

1. **Credentials** (*Manage Jenkins → Credentials → System → Global*). Add two of type "Username with password":
   - `kaggle-api`: username = Kaggle username, password = Kaggle key
   - `dockerhub`: username = Docker Hub username, password = Docker Hub token
2. **New Item → Freestyle project**, named `pdc-a2-fa23-bcs-139`:
   - *Source Code Management → Git*: your repo URL, branch `*/main`.
   - *Build Triggers*: tick **GitHub hook trigger for GITScm polling**.
   - *Build Environment*: tick **Use secret text(s) or file(s)** and add two "Username and password (separated)" bindings:
     - `kaggle-api` → `KAGGLE_USERNAME` / `KAGGLE_KEY`
     - `dockerhub` → `DOCKERHUB_USER` / `DOCKERHUB_TOKEN`
   - *Build Steps → Execute shell*: `bash jenkins/build.sh`
3. **GitHub webhook** (repo *Settings → Webhooks → Add*):
   - Payload URL: `http://<vm-ip>:8080/github-webhook/`
   - Content type: `application/json`
   - Event: just the push event.
4. **Visibility** (*Manage Jenkins → Security → Authorization*): select **Logged-in users can do anything** and tick **Allow anonymous read access**.
5. *Manage Jenkins → System → Jenkins URL*: set it to `http://<vm-ip>:8080/`.

### 4. Test the whole loop
```bash
python3 scripts/make_test_batch.py train.txt data/batch_selftest.csv 1000
git add data/batch_selftest.csv && git commit -m "self-test batch" && git push
```
Watch the Jenkins build. It should run for about 15–25 minutes and end with `model deployed` or `model rejected`. Either is fine as long as the result is consistent.

You can also run the grader-style check from a Kaggle notebook that has internet on:
```bash
python check_app.py http://<vm-ip>:8000 test.txt <food-101>/images 200
```

### 5. Keep running
Leave the VM, Jenkins and the container running until grading is over. The container uses `--restart always`, and Jenkins is enabled as a service, so both come back after a reboot. Make sure the VM's public IP does not change: attach an Elastic IP.

## Notes
- The free Kaggle GPU quota is about 30 h/week. The first run takes about 1–1.3 h and each retrain about 12–15 min.
- `train.py` also supports local CPU smoke tests (`ARCH=resnet18 NO_PRETRAINED=1 WORLD_OVERRIDE=2 INPUT_ROOT=... OUTPUT_DIR=...`). These were used to test the DDP, first-run and retrain code paths.
