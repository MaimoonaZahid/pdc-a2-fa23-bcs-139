"""Fair 1-GPU vs 2-GPU epoch timing (FA23-BCS-139, PDC Assignment 2 - Speedup section).

The first training run timed its 1-GPU epoch while Kaggle was still reading the
5 GB of Food-101 images from storage for the first time (cold cache), which made
the 2-GPU speedup look like 6.4x. Here every training image is read once first
(warm cache), then ONE epoch is timed on 1 GPU and ONE epoch on 2 GPUs with
exactly the same code, data and per-GPU batch size as kaggle/train.py.

Run in a Kaggle notebook (GPU T4 x2) whose first cell writes train.py:
    !python bench.py
Nothing is saved except bench_results.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402  (same folder)


def main():
    n_gpu = T.gpu_count()
    T.log(f"GPU count: {n_gpu}")
    if n_gpu < 2:
        raise SystemExit("Need GPU T4 x2 for this benchmark")
    food = T.find_food_root()
    train_ids, test_ids, _ = T.split(T.SEED, food, T.TRAIN_FRAC, T.TEST_FRAC)
    if T.MAX_TRAIN:
        train_ids = train_ids[:T.MAX_TRAIN]
    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    items = [(i, cidx[i.split("/")[0]]) for i in train_ids]
    img_dir = food / "images"

    # 1) warm the page cache: read every training image once (parallel I/O)
    def read(iid):
        with open(img_dir / f"{iid}.jpg", "rb") as f:
            return len(f.read())

    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        nbytes = sum(ex.map(read, train_ids, chunksize=256))
    warm_s = time.time() - t0
    T.log(f"cache warm-up: read {len(train_ids)} images ({nbytes / 2**30:.2f} GB) in {warm_s:.0f}s  "
          f"host RAM {T.host_ram()}")

    T.prefetch_pretrained_weights()
    base = {"classes": classes, "image_dir": str(img_dir), "test_items": [], "seed": T.SEED,
            "cuda": True, "train_items": items, "init": "imagenet", "epochs": 1,
            "warmup_epochs": 1, "lr": T.LR_FIRST, "evaluate": False, "save_to": None}

    # 2) one epoch on 1 GPU, then one epoch on 2 GPUs (both with a warm cache)
    r1 = T.run_distributed(1, {**base, "tag": "bench-1gpu-warm"})
    r2 = T.run_distributed(2, {**base, "tag": "bench-2gpu-warm"})
    t1, t2 = r1["epoch_times_s"][0], r2["epoch_times_s"][0]
    res = {
        "images_per_epoch": len(items),
        "batch_per_gpu": T.BATCH_PER_GPU,
        "cache_warmup_s": round(warm_s, 1),
        "epoch_time_1gpu_s": round(t1, 1),
        "epoch_time_2gpu_s": round(t2, 1),
        "throughput_1gpu_img_s": round(len(items) / t1, 1),
        "throughput_2gpu_img_s": round(len(items) / t2, 1),
        "speedup_2gpu": round(t1 / t2, 2),
        "parallel_efficiency": round(t1 / t2 / 2, 2),
    }
    (T.OUT_DIR / "bench_results.json").write_text(json.dumps(res, indent=2))
    T.log("BENCHMARK RESULT (warm cache):\n" + json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
