"""Two-stage MobileNetV2 training for PA4, RU2, SI3 with Outlier Exposure + Cosine Prototype Gate."""

from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gasketvision import config, db
from gasketvision.identifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODEL_PATH,
    build_mobilenet_v2,
    crop_roi_bgr,
    eval_transform,
    forward_with_embedding,
)

TARGET_CLASSES = ["PA4", "RU2", "SI3"]
MODEL_VERSION = "mobilenetv2_3cls_oe_v2"
OE_WEIGHT = 0.55


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180, fill=(128, 128, 128)),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.90, 1.10), fill=(128, 128, 128)),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class GasketCropDataset(Dataset):
    def __init__(self, records: List[dict], class_to_idx: Optional[Dict[str, int]], tfm):
        self.records = records
        self.class_to_idx = class_to_idx
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = config.ROOT / rec["path"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        roi = json.loads(rec["roi_json"]) if rec["roi_json"] else None
        crop = crop_roi_bgr(img, roi)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.tfm(rgb)
        label = self.class_to_idx[rec["category"]] if self.class_to_idx else -1
        return tensor, label, rec


def fetch_split_records(conn) -> Tuple[Dict[str, List[dict]], Dict[str, List[dict]]]:
    rows = conn.execute(
        """SELECT i.image_id, i.path, i.roi_json, i.session_id, i.split, s.category
           FROM images i
           JOIN stacks s USING(stack_id)
           JOIN specs p ON p.category = s.category
           WHERE s.source = 'real' AND p.active = 1 AND i.split IS NOT NULL
           ORDER BY i.image_id"""
    ).fetchall()

    targets: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    unknowns: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        d = dict(r)
        if d["category"] in TARGET_CLASSES:
            targets[d["split"]].append(d)
        else:
            unknowns[d["split"]].append(d)
    return targets, unknowns


@torch.inference_mode()
def collect_outputs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_embs, all_labels = [], [], []
    for x, y, _ in loader:
        x = x.to(device)
        logits, emb = forward_with_embedding(model, x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_embs.append(emb.cpu().numpy())
        all_labels.append(y.numpy())
    if not all_probs:
        return np.zeros((0, len(TARGET_CLASSES))), np.zeros((0, 1280)), np.zeros((0,), dtype=int)
    return (
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_embs, axis=0),
        np.concatenate(all_labels, axis=0),
    )


def compute_prototypes(embs: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    protos = []
    for c in range(num_classes):
        cls_embs = embs[labels == c]
        mean_vec = cls_embs.mean(axis=0)
        mean_vec /= max(1e-8, float(np.linalg.norm(mean_vec)))
        protos.append(mean_vec)
    return np.stack(protos, axis=0).astype(np.float32)


def run_epoch_oe(
    model: nn.Module,
    target_loader: DataLoader,
    unknown_loader: Optional[DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    unk_iter = itertools.cycle(unknown_loader) if (unknown_loader and len(unknown_loader) > 0) else None

    for x_t, y_t, _ in target_loader:
        x_t, y_t = x_t.to(device), y_t.to(device)
        optimizer.zero_grad()
        logits_t, _ = forward_with_embedding(model, x_t)
        loss_t = criterion(logits_t, y_t)

        if unk_iter is not None:
            x_u, _, _ = next(unk_iter)
            x_u = x_u.to(device)
            logits_u, _ = forward_with_embedding(model, x_u)
            # Outlier exposure: push unknown predictions toward uniform [1/3, 1/3, 1/3]
            loss_u = -F.log_softmax(logits_u, dim=1).mean()
            loss = loss_t + OE_WEIGHT * loss_u
        else:
            loss = loss_t

        loss.backward()
        optimizer.step()
        total_loss += float(loss_t.item()) * len(y_t)
        correct += int((logits_t.argmax(dim=1) == y_t).sum().item())
        total += len(y_t)
    return total_loss / max(1, total), correct / max(1, total)


def calibrate_thresholds(
    val_t_probs: np.ndarray,
    val_t_embs: np.ndarray,
    val_t_y: np.ndarray,
    val_u_probs: np.ndarray,
    val_u_embs: np.ndarray,
    prototypes: np.ndarray,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Select confidence, margin & cosine-similarity thresholds on VAL only."""
    t_pred = val_t_probs.argmax(axis=1)
    t_top1 = val_t_probs.max(axis=1)
    t_part = np.partition(val_t_probs, -2, axis=1)
    t_margin = t_part[:, -1] - t_part[:, -2]
    t_sims = (val_t_embs @ prototypes.T)[np.arange(len(t_pred)), t_pred]
    t_correct = t_pred == val_t_y

    if len(val_u_probs):
        u_pred = val_u_probs.argmax(axis=1)
        u_top1 = val_u_probs.max(axis=1)
        u_part = np.partition(val_u_probs, -2, axis=1)
        u_margin = u_part[:, -1] - u_part[:, -2]
        u_sims = (val_u_embs @ prototypes.T)[np.arange(len(u_pred)), u_pred]
    else:
        u_top1 = u_margin = u_sims = np.array([])

    best_score = -1.0
    best_cfg = (0.75, 0.15, 0.70)
    best_stats: Dict[str, float] = {}

    for c_thr in np.arange(0.55, 0.96, 0.025):
        for m_thr in (0.10, 0.15, 0.20, 0.25):
            for s_thr in np.arange(0.50, 0.91, 0.05):
                acc_mask = (t_top1 >= c_thr) & (t_margin >= m_thr) & (t_sims >= s_thr)
                known_recall = float((acc_mask & t_correct).mean())
                false_accept_wrong = float((acc_mask & (~t_correct)).mean())
                if len(u_top1):
                    unk_rej = float(((u_top1 < c_thr) | (u_margin < m_thr) | (u_sims < s_thr)).mean())
                else:
                    unk_rej = 1.0
                score = 0.52 * known_recall + 0.48 * unk_rej - 0.50 * false_accept_wrong
                if score > best_score:
                    best_score = score
                    best_cfg = (round(float(c_thr), 3), round(float(m_thr), 3), round(float(s_thr), 3))
                    best_stats = {
                        "val_known_accept_acc": round(known_recall, 4),
                        "val_unknown_reject_rate": round(unk_rej, 4),
                    }
    return best_cfg[0], best_cfg[1], best_cfg[2], best_stats


def main() -> None:
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with db.session() as conn:
        targets, unknowns = fetch_split_records(conn)

    for sp in ("train", "val", "test"):
        if not targets[sp]:
            raise RuntimeError(f"No target images in split '{sp}'. Run: python scripts/make_split.py --group-by session")

    print(
        f"Target counts  -> train: {len(targets['train'])}, val: {len(targets['val'])}, test: {len(targets['test'])}"
    )
    print(
        f"Unknown counts -> train: {len(unknowns['train'])}, val: {len(unknowns['val'])}, test: {len(unknowns['test'])}"
    )

    class_to_idx = {c: i for i, c in enumerate(TARGET_CLASSES)}
    train_ds = GasketCropDataset(targets["train"], class_to_idx, train_transform())
    train_eval_ds = GasketCropDataset(targets["train"], class_to_idx, eval_transform())
    train_unk_ds = GasketCropDataset(unknowns["train"], None, train_transform())
    val_ds = GasketCropDataset(targets["val"], class_to_idx, eval_transform())
    test_ds = GasketCropDataset(targets["test"], class_to_idx, eval_transform())
    val_unk_ds = GasketCropDataset(unknowns["val"], None, eval_transform())
    test_unk_ds = GasketCropDataset(unknowns["test"], None, eval_transform())

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=32, shuffle=False, num_workers=0)
    train_unk_loader = DataLoader(train_unk_ds, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    val_unk_loader = DataLoader(val_unk_ds, batch_size=32, shuffle=False, num_workers=0)
    test_unk_loader = DataLoader(test_unk_ds, batch_size=32, shuffle=False, num_workers=0)

    model = build_mobilenet_v2(num_classes=len(TARGET_CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_val_acc = 0.0
    best_state = None

    def val_joint_score() -> Tuple[float, float]:
        vp, _, vy = collect_outputs(model, val_loader, device)
        up, _, _ = collect_outputs(model, val_unk_loader, device)
        v_acc = float((vp.argmax(axis=1) == vy).mean())
        # Reward high confidence on targets + low confidence on unknowns
        t_conf = float(vp.max(axis=1).mean())
        u_conf = float(up.max(axis=1).mean()) if len(up) else 0.33
        return v_acc + 0.25 * (t_conf - u_conf), v_acc

    # ---- Stage 1: Freeze backbone, train head with Outlier Exposure ----
    print("\n--- Stage 1: Training classifier head with Outlier Exposure (backbone frozen) ---")
    for p in model.features.parameters():
        p.requires_grad = False
    opt1 = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, 13):
        tr_loss, tr_acc = run_epoch_oe(model, train_loader, train_unk_loader, criterion, opt1, device)
        sc, val_acc = val_joint_score()
        if sc > best_score:
            best_score, best_val_acc = sc, val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/12 | train_loss={tr_loss:.4f} train_acc={tr_acc:.1%} | val_acc={val_acc:.1%}")

    # ---- Stage 2: Fine-tune upper MobileNetV2 layers ----
    print("\n--- Stage 2: Fine-tuning upper MobileNetV2 layers with Outlier Exposure ---")
    for idx, block in enumerate(model.features):
        for p in block.parameters():
            p.requires_grad = idx >= 11
    opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=20)

    for epoch in range(1, 21):
        tr_loss, tr_acc = run_epoch_oe(model, train_loader, train_unk_loader, criterion, opt2, device)
        sched2.step()
        sc, val_acc = val_joint_score()
        if sc > best_score:
            best_score, best_val_acc = sc, val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/20 | train_loss={tr_loss:.4f} train_acc={tr_acc:.1%} | val_acc={val_acc:.1%}")

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()

    # Compute L2-normalized prototypes on TRAIN target embeddings
    _, tr_embs, tr_y = collect_outputs(model, train_eval_loader, device)
    prototypes = compute_prototypes(tr_embs, tr_y, len(TARGET_CLASSES))

    # Calibrate thresholds on VAL
    val_t_probs, val_t_embs, val_t_y = collect_outputs(model, val_loader, device)
    val_u_probs, val_u_embs, _ = collect_outputs(model, val_unk_loader, device)
    conf_thr, margin_thr, sim_thr, cal_stats = calibrate_thresholds(
        val_t_probs, val_t_embs, val_t_y, val_u_probs, val_u_embs, prototypes
    )
    print(
        f"\nCalibrated rejection thresholds (on VAL): conf >= {conf_thr:.2f}, margin >= {margin_thr:.2f}, "
        f"cos_sim >= {sim_thr:.2f} | {cal_stats}"
    )

    # Final Evaluation on untouched TEST session
    test_t_probs, test_t_embs, test_t_y = collect_outputs(model, test_loader, device)
    test_u_probs, test_u_embs, _ = collect_outputs(model, test_unk_loader, device)

    test_pred_idx = test_t_probs.argmax(axis=1)
    raw_test_acc = float((test_pred_idx == test_t_y).mean())

    t_top1 = test_t_probs.max(axis=1)
    t_part = np.partition(test_t_probs, -2, axis=1)
    t_margin = t_part[:, -1] - t_part[:, -2]
    t_sims = (test_t_embs @ prototypes.T)[np.arange(len(test_pred_idx)), test_pred_idx]
    t_accepted = (t_top1 >= conf_thr) & (t_margin >= margin_thr) & (t_sims >= sim_thr)
    gated_test_acc = float((t_accepted & (test_pred_idx == test_t_y)).mean())

    if len(test_u_probs):
        u_pred_idx = test_u_probs.argmax(axis=1)
        u_top1 = test_u_probs.max(axis=1)
        u_part = np.partition(test_u_probs, -2, axis=1)
        u_margin = u_part[:, -1] - u_part[:, -2]
        u_sims = (test_u_embs @ prototypes.T)[np.arange(len(u_pred_idx)), u_pred_idx]
        unk_reject_rate = float(((u_top1 < conf_thr) | (u_margin < margin_thr) | (u_sims < sim_thr)).mean())
    else:
        unk_reject_rate = 1.0

    cm = np.zeros((len(TARGET_CLASSES), len(TARGET_CLASSES)), dtype=int)
    for yt, yp in zip(test_t_y, test_pred_idx):
        cm[int(yt), int(yp)] += 1

    print("\n================ TEST SESSION RESULTS ================")
    print(f"Closed-set Test Accuracy (3 classes) : {raw_test_acc:.1%} ({int((test_pred_idx == test_t_y).sum())}/{len(test_t_y)})")
    print(f"Threshold-Gated Target Accuracy      : {gated_test_acc:.1%}")
    print(f"Unknown Gasket Rejection Rate (Test) : {unk_reject_rate:.1%} ({len(test_u_probs)} unknown photos)")
    print("\nConfusion Matrix (rows=true, cols=pred):", TARGET_CLASSES)
    for i, cname in enumerate(TARGET_CLASSES):
        print(f"  {cname:<4}: {cm[i].tolist()}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_summary = {
        "best_val_acc": round(best_val_acc, 4),
        "test_closed_set_acc": round(raw_test_acc, 4),
        "test_gated_acc": round(gated_test_acc, 4),
        "test_unknown_reject_rate": round(unk_reject_rate, 4),
        "confusion_matrix": cm.tolist(),
        **cal_stats,
    }
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "classes": TARGET_CLASSES,
            "state_dict": best_state,
            "prototypes": prototypes,
            "conf_threshold": conf_thr,
            "margin_threshold": margin_thr,
            "sim_threshold": sim_thr,
            "metrics": metrics_summary,
        },
        str(MODEL_PATH),
    )
    print(f"\nSaved model -> {MODEL_PATH}")

    with db.session() as conn:
        conn.execute("DELETE FROM results WHERE model_version = ?", (MODEL_VERSION,))
        for probs, sim, rec in zip(test_t_probs, t_sims, targets["test"]):
            order = np.argsort(-probs)
            top1 = float(probs[int(order[0])])
            margin = top1 - float(probs[int(order[1])])
            pred_cat = TARGET_CLASSES[int(order[0])]
            ok = (top1 >= conf_thr) and (margin >= margin_thr) and (float(sim) >= sim_thr)
            conn.execute(
                """INSERT INTO results
                   (image_id, image_path, category_source, pred_category, category_conf,
                    flag_reason, needs_review, status, final_category, model_version, created_at)
                   VALUES (?, ?, 'auto', ?, ?, ?, ?, 'auto_estimated', ?, ?, ?)""",
                (
                    rec["image_id"],
                    rec["path"],
                    pred_cat if ok else "UNKNOWN",
                    round(top1, 4),
                    None if ok else f"Low confidence ({top1:.1%}, sim={sim:.2f})",
                    0 if ok else 1,
                    rec["category"],
                    MODEL_VERSION,
                    db.now(),
                ),
            )
        for probs, sim, rec in zip(test_u_probs, u_sims if len(test_u_probs) else [], unknowns["test"]):
            order = np.argsort(-probs)
            top1 = float(probs[int(order[0])])
            margin = top1 - float(probs[int(order[1])])
            pred_cat = TARGET_CLASSES[int(order[0])]
            ok = (top1 >= conf_thr) and (margin >= margin_thr) and (float(sim) >= sim_thr)
            conn.execute(
                """INSERT INTO results
                   (image_id, image_path, category_source, pred_category, category_conf,
                    flag_reason, needs_review, status, final_category, model_version, created_at)
                   VALUES (?, ?, 'auto', ?, ?, ?, ?, 'auto_estimated', 'UNKNOWN', ?, ?)""",
                (
                    rec["image_id"],
                    rec["path"],
                    pred_cat if ok else "UNKNOWN",
                    round(top1, 4),
                    None if ok else f"Rejected unknown ({top1:.1%}, sim={sim:.2f})",
                    0 if ok else 1,
                    MODEL_VERSION,
                    db.now(),
                ),
            )

    report_path = config.ROOT / "reports" / "part3_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "classes": TARGET_CLASSES,
                "conf_threshold": conf_thr,
                "margin_threshold": margin_thr,
                "sim_threshold": sim_thr,
                "metrics": metrics_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()