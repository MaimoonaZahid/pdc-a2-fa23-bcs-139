"""Mimics the grader: /accuracy + /predict on N random images of test.txt.
Run it somewhere that has the Food-101 images (e.g. a Kaggle notebook with internet ON):
  python check_app.py http://<vm-ip>:8000 test.txt /kaggle/input/food-101/.../images 200"""
import json, random, sys, urllib.request
from pathlib import Path
import requests

url, test_txt, img_dir = sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 200
acc = json.load(urllib.request.urlopen(url + "/accuracy"))
print("/accuracy ->", acc)
ids = random.Random(1).sample([l.strip() for l in open(test_txt) if l.strip()], n)
ok = 0
for i, iid in enumerate(ids):
    with open(img_dir / f"{iid}.jpg", "rb") as f:
        r = requests.post(url + "/predict", files={"image": (iid.split('/')[1] + ".jpg", f, "image/jpeg")}).json()
    ok += r["label"] == iid.split("/")[0]
print(f"/predict accuracy on {n} test images: {ok / n:.3f} (reported {acc['accuracy']:.3f}, "
      f"diff {abs(ok / n - acc['accuracy']) * 100:.1f} pp)")
