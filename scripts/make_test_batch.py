"""Make a self-test batch (image_id,label) from YOUR train.txt to exercise the pipeline.
Usage: python scripts/make_test_batch.py train.txt data/batch_selftest.csv [rows]
(The grader's real batch is data/batch_01.csv built from the reserved 10%.)"""
import csv, random, sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random(7).sample(ids, n)
with open(dst, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image_id", "label"])
    for r in rows: w.writerow([r, r.split("/")[0]])
print(f"wrote {n} rows to {dst}")
