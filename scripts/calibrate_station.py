"""Fast on-site domain calibration using a newly captured station session."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gasketvision import config, db
from gasketvision.identifier import MODEL_PATH, build_mobilenet_v2, eval_transform
from scripts.train_identifier import (
    GasketCropDataset,
    TARGET_CLASSES,
    collect_outputs,
    compute_prototypes,
    run_epoch_oe,
    seed_everything,
    train_transform,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt identifier_v1.pt to a new station session.")
    parser.add_argument("--session", required=True, help="Session ID captured at the station (e.g. STATION-01)")
    parser.add_argument("--epochs", type=int, default=10, help="Fine-tuning epochs (default: 10)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Fine-tuning learning rate (default: 5e-5)")
    args = parser.parse_args()

    seed_everything()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Base model not found at {MODEL_PATH}. Run train_identifier.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with db.session() as conn:
        station_rows = [
            dict(r)
            for r in conn.execute(
                """SELECT i.image_id, i.path, i.roi_json, i.session_id, s.category
                   FROM images i JOIN stacks s USING(stack_id)
                   WHERE s.source = 'real' AND i.session_id = ?""",
                (args.session,),
            ).fetchall()
        ]
        base_rows = [
            dict(r)
            for r in conn.execute(
                """SELECT i.image_id, i.path, i.roi_json, i.session_id, s.category
                   FROM images i JOIN stacks s USING(stack_id)
                   WHERE s.source = 'real' AND i.split = 'train'"""
            ).fetchall()
        ]

    st_targets = [r for r in station_rows if r["category"] in TARGET_CLASSES]
    st_unknowns = [r for r in station_rows if r["category"] not in TARGET_CLASSES]
    if not st_targets:
        raise RuntimeError(f"No PA4/RU2/SI3 images found for session '{args.session}'.")

    # Backup existing model before overwriting
    bdir = MODEL_PATH.parent / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bpath = bdir / f"identifier_v1_before_{args.session}_{stamp}.pt"
    shutil.copy2(MODEL_PATH, bpath)
    print(f"Backed up previous model -> {bpath}")

    # Blend station photos (2x weight) with original train photos to prevent forgetting
    base_targets = [r for r in base_rows if r["category"] in TARGET_CLASSES]
    base_unknowns = [r for r in base_rows if r["category"] not in TARGET_CLASSES]
    combined_targets = st_targets * 2 + base_targets
    combined_unknowns = st_unknowns * 2 + base_unknowns

    print(
        f"Station session '{args.session}': {len(st_targets)} target + {len(st_unknowns)} unknown photos "
        f"(blended with {len(base_targets)} base train targets)."
    )

    ckpt = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
    classes = list(ckpt["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    model = build_mobilenet_v2(num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    for idx, block in enumerate(model.features):
        for p in block.parameters():
            p.requires_grad = idx >= 11

    train_loader = DataLoader(GasketCropDataset(combined_targets, class_to_idx, train_transform()), batch_size=16, shuffle=True)
    unk_loader = DataLoader(GasketCropDataset(combined_unknowns, None, train_transform()), batch_size=16, shuffle=True)
    proto_loader = DataLoader(GasketCropDataset(st_targets + base_targets, class_to_idx, eval_transform()), batch_size=32, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        loss, acc = run_epoch_oe(model, train_loader, unk_loader, criterion, opt, device)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | loss={loss:.4f} | acc={acc:.1%}")

    _, embs, labels = collect_outputs(model, proto_loader, device)
    prototypes = compute_prototypes(embs, labels, len(classes))

    ckpt["state_dict"] = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt["prototypes"] = prototypes
    ckpt["model_version"] = f"mobilenetv2_3cls_{args.session}"
    torch.save(ckpt, str(MODEL_PATH))
    print(f"Updated live model -> {MODEL_PATH} (server auto-reloads on next prediction)")


if __name__ == "__main__":
    main()