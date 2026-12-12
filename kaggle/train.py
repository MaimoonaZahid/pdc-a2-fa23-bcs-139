"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-139).

Runs as a Kaggle *script* kernel on GPU T4 x2 and is launched by
`kaggle kernels push -p kaggle/`.

Two cases (decided automatically):
  * FIRST RUN  - the checkpoint dataset has no model.pt:
        ImageNet-pretrained ResNet-50, trained on all of train.txt for EPOCHS_FIRST
        epochs with DistributedDataParallel on every visible GPU. Before that, one
        epoch is timed on a single GPU so the report can show the 1-GPU vs 2-GPU
        speedup (this benchmark is NOT counted in train_minutes).
  * RETRAIN    - the checkpoint dataset already has model.pt:
        load it and train RETRAIN_EPOCHS epochs on the new batch rows (label taken
        from the CSV's `label` column) + RETRAIN_REPLAY random images of train.txt.

Both cases evaluate top-1 accuracy on test.txt (never trained on) and write
/kaggle/working/model.pt and /kaggle/working/metrics.json.

Parallelism: one process per GPU (DDP + NCCL), processes are forked from this
script, each process gets its own shard of the data (DistributedSampler) and
gradients are all-reduced after every backward pass. Test evaluation is sharded
the same way and the correct/total counts are all-reduced.
"""
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- config
STUDENT_ID = "FA23-BCS-139"
SEED = 584383146
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2
FOOD_SLUG = "food-101"                       # dansbecker/food-101
BATCH_SLUG = "fa23-bcs-139-batches"          # <your-kaggle-user>/fa23-bcs-139-batches
CKPT_SLUG = "fa23-bcs-139-checkpoint"        # <your-kaggle-user>/fa23-bcs-139-checkpoint

ARCH = os.environ.get("ARCH", "resnet50")
IMG = 224
BATCH_PER_GPU = int(os.environ.get("BATCH_PER_GPU", 96))
EPOCHS_FIRST = int(os.environ.get("EPOCHS_FIRST", 18))     # 15-20 required
EPOCHS_RETRAIN = int(os.environ.get("EPOCHS_RETRAIN", 5))
RETRAIN_REPLAY = int(os.environ.get("RETRAIN_REPLAY", 30000))
LR_FIRST = 0.03          # for a global batch of 192 (SGD, nesterov)
LR_RETRAIN = 0.003       # small LR when continuing from the checkpoint
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
BENCH_1GPU = os.environ.get("BENCH_1GPU", "1") == "1"   # time 1 epoch on 1 GPU (first run only)

INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
OUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/kaggle/working"))
MAX_TRAIN = int(os.environ.get("MAX_TRAIN", 0))   # >0 only for local smoke tests
MAX_TEST = int(os.environ.get("MAX_TEST", 0))

os.environ.setdefault("NCCL_P2P_DISABLE", "1")     # T4s on Kaggle talk over PCIe anyway; avoids P2P hangs


def host_ram():
    """'used/total GB' of host RAM - Kaggle restarts the session when this hits the limit."""
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return f"{(m['MemTotal'] - m['MemAvailable']) / 2**20:.1f}/{m['MemTotal'] / 2**20:.1f} GB"
    except Exception:
        return "?"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ------------------------------------------------------------- split (== split.py)
def split(seed, food_dir, tr=0.70, te=0.20):
    """Identical to Appendix A split.py, so train/test match the grader's."""
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):  # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)  # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


# ------------------------------------------------------------------ input discovery
def _dirs_up_to(root, depth):
    out, frontier = [], [root]
    for _ in range(depth):
        nxt = []
        for d in frontier:
            try:
                for e in os.scandir(d):
                    if e.is_dir() and e.name not in ("images",):
                        nxt.append(Path(e.path))
            except OSError:
                pass
        out += nxt
        frontier = nxt
    return out


def find_food_root():
    for d in [INPUT_ROOT] + _dirs_up_to(INPUT_ROOT, 6):
        if (d / "meta" / "classes.txt").is_file() and (d / "images").is_dir():
            return d
    raise FileNotFoundError(f"Food-101 (meta/ + images/) not found under {INPUT_ROOT}")


def find_dataset_dir(slug):
    for d in _dirs_up_to(INPUT_ROOT, 4):
        if d.name == slug:
            return d
    return None


def find_file(base, pattern):
    if base is None:
        return []
    return sorted(Path(p) for p in glob.glob(str(base / "**" / pattern), recursive=True))


def gpu_count():
    """Count GPUs WITHOUT initialising CUDA in the parent (we fork workers later)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except Exception:
        return 0


# --------------------------------------------------------------------------- model
def build_model(num_classes, pretrained):
    import torch.nn as nn
    import torchvision
    pretrained = pretrained and os.environ.get("NO_PRETRAINED") != "1"   # smoke tests only
    if ARCH == "resnet50":
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = torchvision.models.resnet50(weights=w)
    elif ARCH == "resnet18":   # only used for quick local smoke tests
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=w)
    else:
        raise ValueError(ARCH)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def prefetch_pretrained_weights():
    """Download the ImageNet weights once in the parent (no tensor ops -> fork-safe)."""
    import torch
    import torchvision
    if os.environ.get("NO_PRETRAINED") == "1":
        return
    w = {"resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
         "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1}[ARCH]
    dst = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(w.url)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        log("downloading ImageNet weights:", w.url)
        torch.hub.download_url_to_file(w.url, str(dst), progress=False)


# ------------------------------------------------------------------------- dataset
class FoodDataset:
    """items: list of (image_id, class_index). Returns uint8 CHW tensors; the
    float conversion + normalisation is done on the GPU to save the 4 Kaggle CPUs."""

    def __init__(self, image_dir, items, train):
        from torchvision import transforms as T
        self.image_dir, self.items, self.train = Path(image_dir), items, train
        if train:
            self.tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.3, 1.0)),
                                 T.RandomHorizontalFlip(), T.PILToTensor()])
        else:  # must stay identical to app/main.py
            self.tf = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.PILToTensor()])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        image_id, y = self.items[i]
        img = Image.open(self.image_dir / f"{image_id}.jpg")
        if self.train:
            img.draft("RGB", (192, 192))   # JPEG decode at reduced scale: ~2x faster decoding
        return self.tf(img.convert("RGB")), y


# ------------------------------------------------------------ distributed worker
def worker(rank, world, job):
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    use_cuda = torch.cuda.is_available() and job["cuda"]
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(job["port"])
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world)
    if use_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        torch.backends.cudnn.benchmark = True
    else:
        dev = torch.device("cpu")
    torch.manual_seed(job["seed"] + rank)
    is_main = rank == 0

    n_cls = len(job["classes"])
    model = build_model(n_cls, pretrained=job["init"] == "imagenet")
    if job["init"] != "imagenet":
        ck = torch.load(job["init"], map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state_dict"])
    model = model.to(dev, memory_format=torch.channels_last)
    model = DDP(model, device_ids=[rank] if use_cuda else None)

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255

    def prep(x):
        x = x.to(dev, non_blocking=True).float()
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last)

    n_workers = max(1, (os.cpu_count() or 2) // world)
    train_ds = FoodDataset(job["image_dir"], job["train_items"], train=True)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=job["seed"], drop_last=True)
    loader = DataLoader(train_ds, batch_size=BATCH_PER_GPU, sampler=sampler, num_workers=n_workers,
                        pin_memory=use_cuda, drop_last=True, persistent_workers=True,
                        prefetch_factor=4)

    epochs = job["epochs"]
    steps_per_epoch = max(1, len(loader))
    total = epochs * steps_per_epoch
    warm = job["warmup_epochs"] * steps_per_epoch
    lr = job["lr"]
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": WEIGHT_DECAY},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=lr, momentum=0.9, nesterov=True)

    def lr_at(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    if is_main:
        log(f"[{job['tag']}] world={world} device={dev} images={len(train_ds)} "
            f"steps/epoch={steps_per_epoch} epochs={epochs} global_batch={BATCH_PER_GPU * world}")
    epoch_times = []
    dist.barrier()
    t_train0 = time.time()
    for ep in range(epochs):
        sampler.set_epoch(ep)
        model.train()
        t0 = time.time()
        run_loss = torch.zeros(2, device=dev)
        for i, (x, y) in enumerate(loader):
            x, y = prep(x), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()          # DDP all-reduces gradients here
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += torch.stack([loss.detach().float(), torch.ones((), device=dev)])
            if is_main and i % 100 == 0:
                log(f"  ep {ep + 1}/{epochs} step {i}/{steps_per_epoch} loss {loss.item():.3f} "
                    f"lr {sched.get_last_lr()[0]:.5f}")
        if use_cuda:
            torch.cuda.synchronize()
        dist.barrier()
        dist.all_reduce(run_loss)
        dt = time.time() - t0
        epoch_times.append(dt)
        if is_main:
            log(f"[{job['tag']}] epoch {ep + 1}/{epochs} done in {dt:.1f}s  "
                f"mean loss {(run_loss[0] / run_loss[1]).item():.4f}  host RAM {host_ram()}")
    train_seconds = time.time() - t_train0

    result = {"epoch_times_s": epoch_times, "train_seconds": train_seconds, "world": world}

    if job["evaluate"]:
        model.eval()
        test_items = job["test_items"]
        shard = test_items[rank::world]                       # exact sharding, no padding
        test_ds = FoodDataset(job["image_dir"], shard, train=False)
        tl = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=n_workers,
                        pin_memory=use_cuda)
        counts = torch.zeros(2, device=dev, dtype=torch.float64)
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_cuda):
            for x, y in tl:
                pred = model(prep(x)).argmax(1).cpu()
                counts[0] += (pred == y).sum().item()
                counts[1] += len(y)
        dist.all_reduce(counts)
        result["accuracy"] = counts[0].item() / counts[1].item()
        result["test_images"] = int(counts[1].item())
        result["eval_seconds"] = time.time() - t0
        if is_main:
            log(f"[{job['tag']}] TEST top-1 accuracy = {result['accuracy']:.4f} "
                f"on {result['test_images']} images ({result['eval_seconds']:.0f}s)")

    if is_main:
        if job.get("save_to"):
            sd = {k: v.detach().cpu().contiguous() for k, v in model.module.state_dict().items()}
            torch.save({"arch": ARCH, "img_size": IMG, "classes": job["classes"], "state_dict": sd},
                       job["save_to"])
            log("saved", job["save_to"])
        Path(job["result_file"]).write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


def run_distributed(world, job):
    import torch.multiprocessing as mp
    job = dict(job)
    job["port"] = random.randint(20000, 40000)
    job["result_file"] = str(OUT_DIR / f".result_{job['tag']}.json")
    # 'fork' works no matter how Kaggle launches this script (no re-import of __main__).
    # The parent process never touches CUDA, so forking is safe.
    mp.start_processes(worker, args=(world, job), nprocs=world, join=True, start_method="fork")
    res = json.loads(Path(job["result_file"]).read_text())
    os.remove(job["result_file"])
    return res


# ---------------------------------------------------------------------------- main
def main():
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_gpu = gpu_count()
    log(f"GPU count: {n_gpu}")
    try:
        log(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"],
                           capture_output=True, text=True).stdout.strip())
    except Exception:
        pass
    cuda = n_gpu > 0
    world = int(os.environ.get("WORLD_OVERRIDE", 0)) or max(1, n_gpu)   # override: CPU smoke tests
    if n_gpu < 2:
        log("WARNING: fewer than 2 GPUs visible - select accelerator 'GPU T4 x2'!")

    food = find_food_root()
    log("Food-101 root:", food)
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    log(f"split: train={len(train_ids)} test={len(test_ids)}")
    (OUT_DIR / "train.txt").write_text("\n".join(train_ids))
    (OUT_DIR / "test.txt").write_text("\n".join(test_ids))
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    lab = lambda iid: cidx[iid.split("/")[0]]
    train_items = [(i, lab(i)) for i in train_ids]
    test_items = [(i, lab(i)) for i in test_ids]
    if MAX_TRAIN:
        train_items = random.Random(0).sample(train_items, min(MAX_TRAIN, len(train_items)))
    if MAX_TEST:
        test_items = test_items[:MAX_TEST]

    ckpt_dir = find_dataset_dir(CKPT_SLUG)
    batch_dir = find_dataset_dir(BATCH_SLUG)
    log("checkpoint dataset:", ckpt_dir, "| batch dataset:", batch_dir)
    ckpt_models = find_file(ckpt_dir, "model.pt")
    build_info = {}
    bi = find_file(batch_dir, "build_info.json")
    if bi:
        build_info = json.loads(bi[0].read_text())
    build_number = build_info.get("build_number", 0)
    image_dir = food / "images"

    base = {"classes": classes, "image_dir": str(image_dir), "test_items": test_items,
            "seed": SEED, "cuda": cuda}

    if not ckpt_models:
        # ============================== FIRST RUN ==============================
        log("MODE: first run (no model.pt in checkpoint dataset) -> ImageNet init, full train.txt")
        prefetch_pretrained_weights()
        bench = {}
        if BENCH_1GPU and n_gpu >= 2:
            log("Benchmark: 1 epoch on 1 GPU (not counted in train_minutes)")
            r1 = run_distributed(1, {**base, "tag": "bench-1gpu", "train_items": train_items,
                                     "init": "imagenet", "epochs": 1, "warmup_epochs": 1,
                                     "lr": LR_FIRST, "evaluate": False, "save_to": None})
            bench["epoch_time_1gpu_s"] = round(r1["epoch_times_s"][0], 1)
        save_to = str(OUT_DIR / "model.pt")
        r = run_distributed(world, {**base, "tag": f"train-{world}gpu", "train_items": train_items,
                                    "init": "imagenet", "epochs": EPOCHS_FIRST, "warmup_epochs": 1,
                                    "lr": LR_FIRST, "evaluate": True, "save_to": save_to})
        et = r["epoch_times_s"]
        # epoch 1 includes cuDNN autotuning / worker start-up -> report the median epoch
        steady = sorted(et)[len(et) // 2]
        bench[f"epoch_time_{world}gpu_s"] = round(steady, 1)
        bench["epoch_time_first_epoch_s"] = round(et[0], 1)
        if "epoch_time_1gpu_s" in bench and world >= 2:
            bench["speedup_2gpu"] = round(bench["epoch_time_1gpu_s"] / steady, 2)
        metrics = {
            "accuracy": round(r["accuracy"], 4),
            "model_version": f"build-{build_number}",
            "trained_on_batch": "none",
            "gpus": world,
            "train_minutes": round(r["train_seconds"] / 60, 1),
            "student_id": STUDENT_ID,
            "arch": ARCH,
            "epochs": EPOCHS_FIRST,
            "train_images": len(train_items),
            "test_images": r["test_images"],
            "benchmark": bench,
            "first_run_kaggle_minutes": round((time.time() - t_start) / 60, 1),
            "jenkins_build": build_number,
            "history": [],
        }
    else:
        # ============================== RETRAIN ===============================
        prev = json.loads((ckpt_models[0].parent / "metrics.json").read_text())
        csvs = [p for p in find_file(batch_dir, "*.csv")]
        if not csvs:
            raise SystemExit("RETRAIN requested but no batch CSV found in the batch dataset")
        batch_csv = csvs[-1]
        batch_name = batch_csv.stem
        log(f"MODE: retrain from {ckpt_models[0]} on batch {batch_name}")
        import csv
        new_items, skipped = [], 0
        with open(batch_csv, newline="") as f:
            for row in csv.DictReader(f):
                iid = (row.get("image_id") or "").strip()
                label = (row.get("label") or "").strip()
                if label not in cidx or not (image_dir / f"{iid}.jpg").is_file():
                    skipped += 1
                    continue
                new_items.append((iid, cidx[label]))         # class always from `label`
        log(f"batch rows used: {len(new_items)} (skipped {skipped})")
        rng = random.Random(SEED + build_number)
        replay = rng.sample(train_items, min(RETRAIN_REPLAY, len(train_items)))
        items = new_items + replay
        log(f"retrain set: {len(new_items)} new + {len(replay)} replay = {len(items)}")
        save_to = str(OUT_DIR / "model.pt")
        r = run_distributed(world, {**base, "tag": f"retrain-{world}gpu", "train_items": items,
                                    "init": str(ckpt_models[0]), "epochs": EPOCHS_RETRAIN,
                                    "warmup_epochs": 0, "lr": LR_RETRAIN, "evaluate": True,
                                    "save_to": save_to})
        hist = list(prev.get("history", []))
        hist.append({k: prev.get(k) for k in ("model_version", "trained_on_batch", "accuracy")})
        metrics = dict(prev)          # keeps gpus + train_minutes of the FIRST run unchanged
        metrics.update({
            "accuracy": round(r["accuracy"], 4),
            "model_version": f"build-{build_number}",
            "trained_on_batch": batch_name,
            "student_id": STUDENT_ID,
            "test_images": r["test_images"],
            "retrain": {"gpus": world, "epochs": EPOCHS_RETRAIN, "new_rows": len(new_items),
                        "replay_rows": len(replay),
                        "train_minutes": round(r["train_seconds"] / 60, 1),
                        "epoch_time_s": round(sorted(r["epoch_times_s"])[len(r["epoch_times_s"]) // 2], 1),
                        "kaggle_minutes": round((time.time() - t_start) / 60, 1),
                        "previous_accuracy": prev.get("accuracy")},
            "jenkins_build": build_number,
            "history": hist,
        })

    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics.json:\n" + json.dumps(metrics, indent=2))
    log(f"total kernel time {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
