"""Type-conditioned MobileNetV2 stack counter (1 vs. 2 gaskets) + combined inspection pipeline."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from . import config, db, identifier

COUNTER_MODEL_PATH = config.ROOT / "models" / "counter_v1.pt"
TARGET_CLASSES = ["PA4", "RU2", "SI3"]
COUNT_CLASSES = [1, 2]
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_CACHE: Dict[str, Any] = {"mtime": None, "path": None, "bundle": None}


class TypeConditionedCounter(nn.Module):
    """MobileNetV2 visual backbone conditioned on the predicted gasket category (PA4/RU2/SI3)."""

    def __init__(self, num_categories: int = 3, num_counts: int = 2, pretrained: bool = False):
        super().__init__()
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        in_features = backbone.classifier[1].in_features  # 1280
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features + num_categories, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_counts),
        )

    def forward(self, x: torch.Tensor, cat_onehot: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = nn.functional.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        fused = torch.cat([feat, cat_onehot], dim=1)
        return self.head(fused)


def counter_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def ensure_results_columns(conn: sqlite3.Connection) -> None:
    """Safely add stack-counting columns to existing results table if missing."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(results)").fetchall()}
    if "pred_count" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN pred_count INTEGER")
    if "count_conf" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN count_conf REAL")
    if "final_count" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN final_count INTEGER")


def load_counter_bundle(model_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = Path(model_path or COUNTER_MODEL_PATH)
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    if _CACHE["bundle"] is not None and _CACHE["mtime"] == mtime and _CACHE["path"] == str(path):
        return _CACHE["bundle"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    categories: List[str] = list(ckpt.get("categories", TARGET_CLASSES))
    counts: List[int] = [int(c) for c in ckpt.get("counts", COUNT_CLASSES)]

    net = TypeConditionedCounter(
        num_categories=len(categories),
        num_counts=len(counts),
        pretrained=False,
    )
    net.load_state_dict(ckpt["state_dict"])
    net.to(device)
    net.eval()

    bundle = {
        "model": net,
        "device": device,
        "categories": categories,
        "counts": counts,
        "conf_threshold": float(ckpt.get("conf_threshold", 0.70)),
        "model_version": str(ckpt.get("model_version", path.stem)),
        "metrics": ckpt.get("metrics", {}),
        "transform": counter_eval_transform(),
    }
    _CACHE.update({"mtime": mtime, "path": str(path), "bundle": bundle})
    return bundle


def counter_status(model_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(model_path or COUNTER_MODEL_PATH)
    if not path.is_file():
        return {
            "ready": False,
            "model_path": str(path),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "message": "Counter not trained yet. Run: python scripts/train_counter.py",
        }
    b = load_counter_bundle(path)
    return {
        "ready": True,
        "model_version": b["model_version"],
        "categories": b["categories"],
        "counts": b["counts"],
        "conf_threshold": b["conf_threshold"],
        "device": str(b["device"]),
        "metrics": b["metrics"],
    }


@torch.inference_mode()
def predict_count_bgr(
    img_bgr: np.ndarray,
    category: str,
    roi: Optional[List[int]] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    bundle = load_counter_bundle(model_path)
    if bundle is None:
        return {
            "counter_ready": False,
            "count_recognized": False,
            "pred_count": None,
            "count_display": "Counter not trained",
            "count_confidence": 0.0,
            "count_threshold": 0.70,
            "count_flag_reason": "Run python scripts/train_counter.py first",
            "count_latency_ms": 0.0,
            "counter_version": None,
            "count_probabilities": [],
        }

    categories = bundle["categories"]
    if category not in categories:
        return {
            "counter_ready": True,
            "count_recognized": False,
            "pred_count": None,
            "count_display": "Skipped (unknown gasket type)",
            "count_confidence": 0.0,
            "count_threshold": bundle["conf_threshold"],
            "count_flag_reason": f"Category '{category}' is not in counter classes",
            "count_latency_ms": 0.0,
            "counter_version": bundle["model_version"],
            "count_probabilities": [],
        }

    t0 = time.perf_counter()
    # Slight extra padding (8%) preserves top/bottom stack edge transitions
    crop = identifier.crop_roi_bgr(img_bgr, roi, pad_ratio=0.08)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    tensor = bundle["transform"](rgb).unsqueeze(0).to(bundle["device"])

    cat_vec = torch.zeros((1, len(categories)), dtype=torch.float32, device=bundle["device"])
    cat_vec[0, categories.index(category)] = 1.0

    if bundle["device"].type == "cuda":
        torch.cuda.synchronize()
    logits = bundle["model"](tensor, cat_vec)
    probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    if bundle["device"].type == "cuda":
        torch.cuda.synchronize()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    counts = bundle["counts"]
    order = np.argsort(-probs)
    top1_idx = int(order[0])
    top1_count = int(counts[top1_idx])
    top1_conf = float(probs[top1_idx])

    thr = bundle["conf_threshold"]
    count_ok = top1_conf >= thr
    count_display = (
        f"{top1_count} gasket" if top1_count == 1 else f"{top1_count} gaskets stacked"
    ) if count_ok else "Uncertain stack height — check manually"

    flag_reason = None if count_ok else f"Count confidence {top1_conf:.1%} < threshold {thr:.0%}"
    count_probs = [
        {"count": int(counts[i]), "prob": round(float(probs[i]), 4)}
        for i in sorted(range(len(counts)), key=lambda k: counts[k])
    ]

    return {
        "counter_ready": True,
        "count_recognized": count_ok,
        "pred_count": top1_count if count_ok else None,
        "top_count_candidate": top1_count,
        "count_display": count_display,
        "count_confidence": round(top1_conf, 4),
        "count_threshold": thr,
        "count_flag_reason": flag_reason,
        "count_latency_ms": latency_ms,
        "counter_version": bundle["model_version"],
        "count_probabilities": count_probs,
    }


def inspect_bytes(
    data: bytes,
    roi: Optional[List[int]] = None,
    conn: Optional[sqlite3.Connection] = None,
) -> Dict[str, Any]:
    """Run Stage 1 (Gasket Identifier) + Stage 2 (1-vs-2 Stack Counter) together."""
    arr = np.frombuffer(data, np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode image bytes.")

    id_res = identifier.predict_bgr(img_bgr, roi=roi, conn=conn)
    if id_res["recognized"]:
        cnt_res = predict_count_bgr(img_bgr, category=id_res["pred_category"], roi=roi)
    else:
        cnt_res = {
            "counter_ready": counter_status()["ready"],
            "count_recognized": False,
            "pred_count": None,
            "count_display": "Not counted (unrecognised gasket)",
            "count_confidence": 0.0,
            "count_threshold": 0.70,
            "count_flag_reason": "Identify gasket type before counting",
            "count_latency_ms": 0.0,
            "counter_version": None,
            "count_probabilities": [],
        }

    total_latency = round(float(id_res["latency_ms"]) + float(cnt_res["count_latency_ms"]), 2)
    needs_review = 1 if (id_res["needs_review"] or (cnt_res["counter_ready"] and not cnt_res["count_recognized"])) else 0

    return {
        **id_res,
        **cnt_res,
        "total_latency_ms": total_latency,
        "needs_review": needs_review,
    }