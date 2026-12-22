"""Train & evaluate the type-conditioned 1-vs-2 stack counter across matched stack sessions."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gasketvision import config, db, identifier
from gasketvision.counter import (
    COUNT_CLASSES,
    COUNTER_MODEL_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    TARGET_CLASSES,
    TypeConditionedCounter,
    counter_eval_transform,
    ensure_results_columns,
)

MODEL_VERSION = "mobilenetv2_counter_1v2_v1"


def seed_everything(seed: int = config.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def counter_train_transform() -> transforms.Compose:
    """Geometry-preserving augmentations (no vertical flip or 180-deg rotation)."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=4, translate=(0.03, 0.03), scale=(0.98, 1.02), fill=(128, 128, 128)),
        transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class StackCountDataset(Dataset):
    def __init__(self, records: List[dict], tfm):
        self.records = records
        self.tfm = tfm
        self.cat_to_idx = {c: i for i, c in enumerate(TARGET_CLASSES)}
        self.cnt_to_idx = {c: i for i, c in enumerate(COUNT_CLASSES)}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = config.ROOT / rec["path"]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        roi = json.loads(rec["roi_json"]) if rec["roi_json"] else None
        crop = identifier.crop_roi_bgr(img, roi, pad_ratio=0.08)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = self.tfm(rgb)

        cat_vec = torch.zeros(len(TARGET_CLASSES), dtype=torch.float32)
        cat_vec[self.cat_to_idx[rec["category"]]] = 1.0
        label = self.cnt_to_idx[int(rec["true_count"])]
        return tensor, cat_vec, label, rec


def fetch_matched_stack_records(conn) -> Tuple[List[str], List[dict]]:
    """Select sessions that contain stacked (count=2) captures and their paired count=1 captures."""
    sess_rows = conn.execute(
        """SELECT DISTINCT i.session_id
           FROM images i
           JOIN stacks s USING(stack_id)
           WHERE s.source = 'real'
             AND s.category IN ('PA4', 'RU2', 'SI3')
             AND s.true_count = 2
             AND i.session_id IS NOT NULL
           ORDER BY i.session_id"""
    ).fetchall()
    matched_sessions = [r["session_id"] for r in sess_rows]
    if len(matched_sessions) < 2:
        raise RuntimeError(
            f"Found only {len(matched_sessions)} session(s) with true_count=2 ({matched_sessions}). "
            "Capture at least 2 sessions with count=1 and count=2."
        )

    placeholders = ",".join("?" for _ in matched_sessions)
    rows = conn.execute(
        f"""SELECT i.image_id, i.path, i.roi_json, i.session_id, s.category, s.true_count
            FROM images i
            JOIN stacks s USING(stack_id)
            WHERE s.source = 'real'
              AND s.category IN ('PA4', 'RU2', 'SI3')
              AND s.true_count IN (1, 2)
              AND i.session_id IN ({placeholders})
            ORDER BY i.session_id, s.category, s.true_count, i.image_id""",
        matched_sessions,
    ).fetchall()
    return matched_sessions, [dict(r) for r in rows]


@torch.inference_mode()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []
    for x, cat_vec, y, _ in loader:
        x, cat_vec = x.to(device), cat_vec.to(device)
        logits = model(x, cat_vec)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
    return np.concatenate(all_probs, axis=0), np.concatenate(all_labels, axis=0)


def fit_counter_model(
    train_records: List[dict],
    device: torch.device,
    epochs_stage1: int = 8,
    epochs_stage2: int = 16,
) -> TypeConditionedCounter:
    train_ds = StackCountDataset(train_records, counter_train_transform())
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)

    # Balanced class weights in case count=1 and count=2 differ slightly
    counts = Counter(int(r["true_count"]) for r in train_records)
    total = sum(counts.values())
    weights = torch.tensor(
        [total / (2.0 * max(1, counts[c])) for c in COUNT_CLASSES],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)

    model = TypeConditionedCounter(
        num_categories=len(TARGET_CLASSES),
        num_counts=len(COUNT_CLASSES),
        pretrained=True,
    ).to(device)

    # Stage 1: Train fusion head with backbone frozen
    for p in model.features.parameters():
        p.requires_grad = False
    opt1 = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(epochs_stage1):
        model.train()
        for x, cat_vec, y, _ in train_loader:
            x, cat_vec, y = x.to(device), cat_vec.to(device), y.to(device)
            opt1.zero_grad()
            loss = criterion(model(x, cat_vec), y)
            loss.backward()
            opt1.step()

    # Stage 2: Fine-tune upper MobileNetV2 layers + fusion head
    for idx, block in enumerate(model.features):
        for p in block.parameters():
            p.requires_grad = idx >= 11
    opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1.2e-4, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs_stage2)
    for _ in range(epochs_stage2):
        model.train()
        for x, cat_vec, y, _ in train_loader:
            x, cat_vec, y = x.to(device), cat_vec.to(device), y.to(device)
            opt2.zero_grad()
            loss = criterion(model(x, cat_vec), y)
            loss.backward()
            opt2.step()
        sched2.step()

    model.eval()
    return model


def calibrate_count_threshold(probs: np.ndarray, y_true: np.ndarray) -> Tuple[float, Dict[str, float]]:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y_true

    best_score = -1.0
    best_thr = 0.70
    best_stats: Dict[str, float] = {}
    for thr in np.arange(0.55, 0.91, 0.05):
        accepted = conf >= thr
        coverage = float(accepted.mean())
        acc_on_accepted = float(correct[accepted].mean()) if accepted.any() else 0.0
        overall_recall = float((accepted & correct).mean())
        score = 0.65 * overall_recall + 0.35 * acc_on_accepted
        if score > best_score:
            best_score = score
            best_thr = round(float(thr), 2)
            best_stats = {
                "cv_accepted_coverage": round(coverage, 4),
                "cv_accepted_precision": round(acc_on_accepted, 4),
                "cv_gated_recall": round(overall_recall, 4),
            }
    return best_thr, best_stats


def main() -> None:
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with db.session() as conn:
        sessions, records = fetch_matched_stack_records(conn)

    print(f"\nMatched 1-vs-2 stack sessions ({len(sessions)}): {sessions}")
    for sess in sessions:
        sub = [r for r in records if r["session_id"] == sess]
        c1 = sum(1 for r in sub if int(r["true_count"]) == 1)
        c2 = sum(1 for r in sub if int(r["true_count"]) == 2)
        print(f"  {sess:<16}: {len(sub):>3} photos (1-gasket: {c1}, 2-stacked: {c2})")

    # ---- 1. Leave-One-Session-Out Cross-Validation across all matched sessions ----
    print("\n--- Running Leave-One-Session-Out Cross-Validation ---")
    oof_probs_list, oof_y_list, oof_records = [], [], []
    fold_accs = {}
    for held_sess in sessions:
        tr_recs = [r for r in records if r["session_id"] != held_sess]
        te_recs = [r for r in records if r["session_id"] == held_sess]
        fold_model = fit_counter_model(tr_recs, device)
        te_loader = DataLoader(StackCountDataset(te_recs, counter_eval_transform()), batch_size=32, shuffle=False)
        probs, y_true = predict_loader(fold_model, te_loader, device)
        acc = float((probs.argmax(axis=1) == y_true).mean())
        fold_accs[held_sess] = round(acc, 4)
        print(f"  Held-out session {held_sess:<14} -> accuracy: {acc:.1%} ({int((probs.argmax(axis=1) == y_true).sum())}/{len(y_true)})")
        oof_probs_list.append(probs)
        oof_y_list.append(y_true)
        oof_records.extend(te_recs)

    oof_probs = np.concatenate(oof_probs_list, axis=0)
    oof_y = np.concatenate(oof_y_list, axis=0)
    oof_pred = oof_probs.argmax(axis=1)
    oof_acc = float((oof_pred == oof_y).mean())
    conf_thr, cal_stats = calibrate_count_threshold(oof_probs, oof_y)

    # ---- 2. Strict Final Split: Train on first N-1 sessions, Test on untouched last session ----
    test_session = sessions[-1]
    train_sessions = sessions[:-1]
    final_train = [r for r in records if r["session_id"] in train_sessions]
    final_test = [r for r in records if r["session_id"] == test_session]

    print(f"\n--- Training final counter on {train_sessions}, testing on untouched '{test_session}' ---")
    final_model = fit_counter_model(final_train, device)
    test_loader = DataLoader(StackCountDataset(final_test, counter_eval_transform()), batch_size=32, shuffle=False)
    test_probs, test_y = predict_loader(final_model, test_loader, device)
    test_pred = test_probs.argmax(axis=1)
    test_conf = test_probs.max(axis=1)
    test_acc = float((test_pred == test_y).mean())
    test_gated = test_conf >= conf_thr
    test_gated_acc = float((test_gated & (test_pred == test_y)).mean())

    cm = np.zeros((2, 2), dtype=int)
    for yt, yp in zip(test_y, test_pred):
        cm[int(yt), int(yp)] += 1

    per_cat_cv = {}
    for cat in TARGET_CLASSES:
        idx = [i for i, r in enumerate(oof_records) if r["category"] == cat]
        if idx:
            per_cat_cv[cat] = round(float((oof_pred[idx] == oof_y[idx]).mean()), 4)

    print("\n================ 1-vs-2 STACK COUNTER RESULTS ================")
    print(f"All-Sessions Out-of-Fold Accuracy ({len(oof_y)} photos) : {oof_acc:.1%} ({int((oof_pred == oof_y).sum())}/{len(oof_y)})")
    print(f"Per-Gasket Out-of-Fold Accuracy                : " + ", ".join(f"{k}: {v:.1%}" for k, v in per_cat_cv.items()))
    print(f"Untouched Test Session ({test_session}) Accuracy   : {test_acc:.1%} ({int((test_pred == test_y).sum())}/{len(test_y)})")
    print(f"Threshold-Gated Test Accuracy (conf >= {conf_thr:.2f})  : {test_gated_acc:.1%}")
    print("\nTest Confusion Matrix (rows=true [1, 2], cols=pred [1, 2]):")
    print(f"  1 gasket : {cm[0].tolist()}")
    print(f"  2 stacked: {cm[1].tolist()}")

    COUNTER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_summary = {
        "oof_all_sessions_acc": round(oof_acc, 4),
        "per_gasket_oof_acc": per_cat_cv,
        "fold_accs": fold_accs,
        "test_session": test_session,
        "test_closed_set_acc": round(test_acc, 4),
        "test_gated_acc": round(test_gated_acc, 4),
        "confusion_matrix_1v2": cm.tolist(),
        **cal_stats,
    }
    torch.save(
        {
            "model_version": MODEL_VERSION,
            "categories": TARGET_CLASSES,
            "counts": COUNT_CLASSES,
            "state_dict": {k: v.cpu() for k, v in final_model.state_dict().items()},
            "conf_threshold": conf_thr,
            "metrics": metrics_summary,
        },
        str(COUNTER_MODEL_PATH),
    )
    print(f"\nSaved counter model -> {COUNTER_MODEL_PATH}")

    with db.session() as conn:
        ensure_results_columns(conn)
        conn.execute("DELETE FROM results WHERE model_version = ?", (MODEL_VERSION,))
        for probs, rec in zip(test_probs, final_test):
            top_idx = int(probs.argmax())
            pred_c = COUNT_CLASSES[top_idx]
            c_conf = float(probs[top_idx])
            ok = c_conf >= conf_thr
            conn.execute(
                """INSERT INTO results
                   (image_id, image_path, category_source, pred_category, category_conf,
                    pred_count, count_conf, flag_reason, needs_review, status,
                    final_category, final_count, model_version, created_at)
                   VALUES (?, ?, 'manual', ?, 1.0, ?, ?, ?, ?, 'auto_estimated', ?, ?, ?, ?)""",
                (
                    rec["image_id"],
                    rec["path"],
                    rec["category"],
                    pred_c if ok else None,
                    round(c_conf, 4),
                    None if ok else f"Uncertain count ({c_conf:.1%})",
                    0 if ok else 1,
                    rec["category"],
                    int(rec["true_count"]),
                    MODEL_VERSION,
                    db.now(),
                ),
            )

    report_path = config.ROOT / "reports" / "part4_counter_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "categories": TARGET_CLASSES,
                "counts": COUNT_CLASSES,
                "conf_threshold": conf_thr,
                "metrics": metrics_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()