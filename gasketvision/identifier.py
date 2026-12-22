"""MobileNetV2 3-gasket identifier + cosine prototype & confidence unknown rejection."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from gasketvision import config, db

MODEL_PATH = config.ROOT / "models" / "identifier_v1.pt"
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_CACHE: Dict[str, Any] = {"mtime": None, "path": None, "bundle": None}


def build_mobilenet_v2(num_classes: int, pretrained: bool = False) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    in_features = net.classifier[1].in_features
    net.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return net


def forward_with_embedding(net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, L2-normalized 1280-D feature embedding)."""
    feat = net.features(x)
    feat = nn.functional.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
    emb = F.normalize(feat, p=2, dim=1)
    logits = net.classifier(feat)
    return logits, emb


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def crop_roi_bgr(img_bgr: np.ndarray, roi: Optional[List[int]], pad_ratio: float = 0.05) -> np.ndarray:
    """Crop [x, y, w, h] with slight context padding; falls back to full image if roi is None."""
    if not roi or len(roi) != 4:
        return img_bgr
    h, w = img_bgr.shape[:2]
    x, y, rw, rh = [int(round(float(v))) for v in roi]
    if rw < 10 or rh < 10:
        return img_bgr
    px = int(round(rw * pad_ratio))
    py = int(round(rh * pad_ratio))
    x1 = max(0, x - px)
    y1 = max(0, y - py)
    x2 = min(w, x + rw + px)
    y2 = min(h, y + rh + py)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return img_bgr
    return img_bgr[y1:y2, x1:x2]


def load_bundle(model_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = Path(model_path or MODEL_PATH)
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    if _CACHE["bundle"] is not None and _CACHE["mtime"] == mtime and _CACHE["path"] == str(path):
        return _CACHE["bundle"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    classes: List[str] = list(ckpt["classes"])
    net = build_mobilenet_v2(num_classes=len(classes), pretrained=False)
    net.load_state_dict(ckpt["state_dict"])
    net.to(device)
    net.eval()

    prototypes = None
    if ckpt.get("prototypes") is not None:
        prototypes = torch.tensor(ckpt["prototypes"], dtype=torch.float32, device=device)
        prototypes = F.normalize(prototypes, p=2, dim=1)

    bundle = {
        "model": net,
        "device": device,
        "classes": classes,
        "conf_threshold": float(ckpt.get("conf_threshold", 0.80)),
        "margin_threshold": float(ckpt.get("margin_threshold", 0.15)),
        "sim_threshold": float(ckpt.get("sim_threshold", 0.0)),
        "prototypes": prototypes,
        "model_version": str(ckpt.get("model_version", path.stem)),
        "metrics": ckpt.get("metrics", {}),
        "transform": eval_transform(),
    }
    _CACHE.update({"mtime": mtime, "path": str(path), "bundle": bundle})
    return bundle


def model_status(model_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(model_path or MODEL_PATH)
    if not path.is_file():
        return {
            "ready": False,
            "model_path": str(path),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "message": "Model not trained yet. Run: python scripts/train_identifier.py",
        }
    b = load_bundle(path)
    return {
        "ready": True,
        "model_version": b["model_version"],
        "classes": b["classes"],
        "conf_threshold": b["conf_threshold"],
        "margin_threshold": b["margin_threshold"],
        "sim_threshold": b["sim_threshold"],
        "device": str(b["device"]),
        "metrics": b["metrics"],
    }


def parse_roi(roi_raw: Any) -> Optional[List[int]]:
    if roi_raw in (None, "", []):
        return None
    if isinstance(roi_raw, str):
        roi_raw = json.loads(roi_raw)
    if isinstance(roi_raw, (list, tuple)) and len(roi_raw) == 4:
        return [int(round(float(v))) for v in roi_raw]
    return None


@torch.inference_mode()
def predict_bgr(
    img_bgr: np.ndarray,
    roi: Optional[List[int]] = None,
    conn: Optional[sqlite3.Connection] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    bundle = load_bundle(model_path)
    if bundle is None:
        raise RuntimeError("Classifier model not found. Run: python scripts/train_identifier.py")

    t0 = time.perf_counter()
    crop = crop_roi_bgr(img_bgr, roi)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = bundle["transform"](rgb).unsqueeze(0).to(bundle["device"])

    if bundle["device"].type == "cuda":
        torch.cuda.synchronize()
    logits, emb = forward_with_embedding(bundle["model"], tensor)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    if bundle["device"].type == "cuda":
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    classes = bundle["classes"]
    order = np.argsort(-probs)
    top1_idx = int(order[0])
    top1_cat = classes[top1_idx]
    top1_conf = float(probs[top1_idx])
    top2_conf = float(probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = top1_conf - top2_conf

    cosine_sim = 1.0
    if bundle["prototypes"] is not None:
        sims = (emb @ bundle["prototypes"].T)[0].detach().cpu().numpy()
        cosine_sim = float(sims[top1_idx])

    conf_thr = bundle["conf_threshold"]
    margin_thr = bundle["margin_threshold"]
    sim_thr = bundle["sim_threshold"]

    reasons = []
    if top1_conf < conf_thr:
        reasons.append(f"confidence {top1_conf:.1%} < threshold {conf_thr:.0%}")
    if margin < margin_thr:
        reasons.append(f"top-2 margin {margin:.1%} < {margin_thr:.0%}")
    if bundle["prototypes"] is not None and cosine_sim < sim_thr:
        reasons.append(f"feature similarity {cosine_sim:.2f} < {sim_thr:.2f}")

    recognized = len(reasons) == 0
    pred_category = top1_cat if recognized else "UNKNOWN"
    display_label = top1_cat if recognized else "Not recognised — needs human check"
    flag_reason = None if recognized else ("Unfamiliar or ambiguous gasket (" + "; ".join(reasons) + ")")

    spec_dict = None
    if recognized and conn is not None:
        row = db.get_spec(conn, top1_cat)
        if row is not None:
            spec_dict = dict(row)

    probabilities = [
        {"category": classes[i], "prob": round(float(probs[i]), 4)}
        for i in order
    ]

    return {
        "recognized": recognized,
        "pred_category": pred_category,
        "top_candidate": top1_cat,
        "display_label": display_label,
        "confidence": round(top1_conf, 4),
        "margin": round(margin, 4),
        "cosine_sim": round(cosine_sim, 4),
        "conf_threshold": conf_thr,
        "sim_threshold": sim_thr,
        "needs_review": 0 if recognized else 1,
        "flag_reason": flag_reason,
        "latency_ms": latency_ms,
        "model_version": bundle["model_version"],
        "probabilities": probabilities,
        "spec": spec_dict,
    }


def predict_bytes(
    data: bytes,
    roi: Optional[List[int]] = None,
    conn: Optional[sqlite3.Connection] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    arr = np.frombuffer(data, np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image bytes.")
    return predict_bgr(img_bgr, roi=roi, conn=conn, model_path=model_path)