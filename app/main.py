"""FastAPI service for the Food-101 classifier (PDC Assignment 2, FA23-BCS-139).

GET  /accuracy -> values from metrics.json packaged with the model in this image
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/app/model"))
torch.set_num_threads(max(1, int(os.environ.get("TORCH_THREADS", os.cpu_count() or 1))))

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
_ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
CLASSES = list(_ckpt["classes"])
_arch = _ckpt.get("arch", "resnet50")
MODEL = getattr(torchvision.models, _arch)(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ckpt["state_dict"])
MODEL.eval()
del _ckpt

# identical to the evaluation transform in kaggle/train.py
IMG = 224
TF = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.PILToTensor()])
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255

app = FastAPI(title="Food-101 classifier", version=str(METRICS.get("model_version")))


@app.get("/")
def root():
    return {"service": "food101-classifier", "student_id": METRICS.get("student_id"),
            "model_version": METRICS.get("model_version"), "endpoints": ["/accuracy", "/predict", "/health"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {
        "accuracy": float(METRICS["accuracy"]),
        "model_version": str(METRICS["model_version"]),
        "trained_on_batch": str(METRICS.get("trained_on_batch", "none")),
        "gpus": int(METRICS["gpus"]),
        "train_minutes": float(METRICS["train_minutes"]),
        "student_id": str(METRICS["student_id"]),
    }


@app.get("/metrics")
def full_metrics():
    return METRICS


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    data = image.file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="field 'image' is not a readable image")
    x = (TF(img).unsqueeze(0).float() - MEAN) / STD
    with torch.inference_mode():
        p = torch.softmax(MODEL(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
