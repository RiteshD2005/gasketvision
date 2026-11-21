"""SYNTHETIC stack generator - SMOKE TESTS ONLY.

Purpose: let you exercise the whole pipeline (DB, split, trainer, counter, API, evaluation)
before real photos exist. Everything it writes is tagged source='synthetic'; the evaluation
suite refuses to include synthetic rows in reported numbers.

It renders a stack seen from ~45 degrees: elliptical top surface (annulus) + cylindrical side
with horizontal seams that follow elliptical arcs, then adds lighting, noise and blur.
"""
import math
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from . import config, db

# base BGR colour and seam visibility per material keyword (0 = invisible seams, 1 = strong)
STYLES = {   # order matters: first keyword found in the material string wins
    "cork": {"color": (90, 140, 185), "seam": 0.45},
    "steel": {"color": (190, 190, 195), "seam": 0.6},
    "metal": {"color": (190, 190, 195), "seam": 0.6},
    "rubber": {"color": (45, 45, 48), "seam": 0.35},
    "silicone": {"color": (60, 70, 200), "seam": 0.35},
    "graphite": {"color": (70, 70, 72), "seam": 0.4},
    "paper": {"color": (150, 175, 195), "seam": 0.45},
}


def _style_for(material: str) -> dict:
    m = (material or "").lower()
    for key, st in STYLES.items():
        if key in m:
            return st
    return STYLES["rubber"]


def render_stack(spec: dict, n: int, rng: np.random.Generator,
                 hard: float = 0.0, size=(800, 600)) -> np.ndarray:
    """Render n stacked gaskets. hard in [0,1] weakens seams and adds blur (harder counting)."""
    W, H = size
    spec = dict(spec)                    # catalogue rows may have no diameters -> plausible defaults
    spec["outer_diam_mm"] = spec.get("outer_diam_mm") or 60.0
    spec["inner_diam_mm"] = spec.get("inner_diam_mm") or 0.65 * spec["outer_diam_mm"]
    spec["thickness_mm"] = max(spec.get("thickness_mm") or 1.0, 0.5)   # very thin parts still visible
    st = _style_for(spec.get("material", ""))
    px_per_mm = float(rng.uniform(5.5, 7.0))
    # shrink the scale if the stack would not fit in the frame (keeps whole stack visible)
    fore0 = math.sin(math.radians(45))
    need_h = (spec["thickness_mm"] * n + spec["outer_diam_mm"]) * fore0 * px_per_mm
    max_h = 0.85 * H
    if need_h > max_h:
        px_per_mm *= max_h / need_h
    od = spec["outer_diam_mm"] * px_per_mm
    idm = spec["inner_diam_mm"] * px_per_mm
    t = spec["thickness_mm"] * px_per_mm
    fore = math.sin(math.radians(45))            # vertical foreshortening at 45 degrees
    a = od / 2
    b = a * fore
    layer_h = t * fore
    total_h = layer_h * n

    # background: soft gradient + noise
    base = int(rng.integers(110, 190))
    bg = np.full((H, W, 3), base, np.uint8).astype(np.float32)
    grad = np.linspace(-18, 18, W, dtype=np.float32)[None, :, None] * float(rng.uniform(-1, 1))
    bg += grad
    img = np.clip(bg, 0, 255).astype(np.uint8)

    cx = int(W / 2 + rng.integers(-40, 41))
    top_cy = int(H / 2 - total_h / 2 + rng.integers(-20, 21))
    color = np.array(st["color"], np.float32) * float(rng.uniform(0.85, 1.15))
    color = np.clip(color, 0, 255)

    # side body: rectangle + lower half ellipse, with cylindrical shading
    side = np.zeros((H, W), np.uint8)
    cv2.rectangle(side, (int(cx - a), top_cy), (int(cx + a), int(top_cy + total_h)), 255, -1)
    cv2.ellipse(side, (cx, int(top_cy + total_h)), (int(a), int(b)), 0, 0, 180, 255, -1)
    xs = np.arange(W, dtype=np.float32)
    shade = 0.65 + 0.35 * np.cos(np.clip((xs - cx) / a, -1, 1) * math.pi / 2)   # darker at edges
    shade = shade[None, :, None]
    side_col = (color[None, None, :] * 0.78) * shade
    m3 = (side > 0)[..., None]
    img = np.where(m3, np.broadcast_to(side_col, img.shape).astype(np.uint8), img)

    # seams: elliptical arcs at each layer boundary (n-1 interior boundaries)
    seam_strength = st["seam"] * (1.0 - 0.75 * hard) * float(rng.uniform(0.8, 1.2))
    seam_img = img.copy()
    for k in range(1, n):
        y = int(round(top_cy + k * layer_h))
        cv2.ellipse(seam_img, (cx, y), (int(a), int(b)), 0, 0, 180, (0, 0, 0), 1, cv2.LINE_AA)
        # thin highlight just above the seam helps edge detectors on real-looking material
        cv2.ellipse(seam_img, (cx, y - 1), (int(a), int(b)), 0, 0, 180, (235, 235, 235), 1, cv2.LINE_AA)
    img = cv2.addWeighted(seam_img, seam_strength, img, 1 - seam_strength, 0)

    # top surface annulus
    top = img.copy()
    cv2.ellipse(top, (cx, top_cy), (int(a), int(b)), 0, 0, 360, tuple(int(v) for v in color), -1, cv2.LINE_AA)
    cv2.ellipse(top, (cx, top_cy), (int(idm / 2), int(idm / 2 * fore)), 0, 0, 360,
                (int(base * 0.6),) * 3, -1, cv2.LINE_AA)
    cv2.ellipse(top, (cx, top_cy), (int(a), int(b)), 0, 0, 360, (20, 20, 20), 1, cv2.LINE_AA)
    img = top

    # global lighting, noise, blur
    img = img.astype(np.float32) * float(rng.uniform(0.85, 1.12)) + float(rng.uniform(-12, 12))
    img += rng.normal(0, 3.0 + 4.0 * hard, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    k = 1 + 2 * int(round(hard * 1.5 + rng.uniform(0, 0.6)))
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)
    return img


def generate_dataset(per_category: int = 12, images_per_stack: int = 3,
                     count_range=(2, 20), seed: int = config.SEED,
                     out_dir: Optional[Path] = None) -> Dict[str, int]:
    """Create synthetic stacks + images and register them in the DB (source='synthetic')."""
    out_dir = out_dir or config.SYNTH_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_stacks = n_images = 0
    with db.session() as c:
        specs = [dict(r) for r in c.execute("SELECT * FROM specs").fetchall()]
        if not specs:
            raise RuntimeError("No specs in DB. Run scripts/init_project.py first.")
        for spec in specs:
            for s in range(per_category):
                sid = f"SYN-{spec['category']}-{s:03d}"
                n = int(rng.integers(count_range[0], count_range[1] + 1))
                sess = f"SYN-S{int(rng.integers(1, 5))}"
                db.upsert_stack(c, sid, sess, spec["category"], n, "synthetic",
                                "synthetic smoke-test data - never report")
                n_stacks += 1
                for k in range(images_per_stack):
                    img = render_stack(spec, n, rng, hard=float(rng.uniform(0, 0.8)))
                    p = out_dir / sid
                    p.mkdir(exist_ok=True)
                    f = p / f"img_{k}.jpg"
                    cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    rel = str(f.relative_to(config.ROOT))
                    if db.add_image(c, sid, rel, img.shape[1], img.shape[0]):
                        n_images += 1
    return {"stacks": n_stacks, "images": n_images}
