"""Image-quality gate (paper: 'checking image clarity', 'poor lighting / severe blur -> recapture').

Rejecting a bad photo at capture time is cheaper than a wrong count downstream.
"""
from typing import Optional, Sequence, Union

import cv2
import numpy as np

from .config import QUALITY, QualityThresholds


def assess(image: Union[str, np.ndarray], th: QualityThresholds = QUALITY,
           roi: Optional[Sequence[int]] = None) -> dict:
    """Return metrics + a pass/fail verdict with human-readable reasons.

    Resolution is checked on the full photo; sharpness/brightness/contrast/clipping are measured inside
    the ROI when one is given (a dark rubber stack on a white table must not fail because of the table)."""
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            return {"ok": False, "reasons": ["unreadable image file"], "metrics": {}}
    else:
        img = image
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if roi:
        x, y, rw, rh = [int(v) for v in roi]
        crop = gray[max(0, y):y + rh, max(0, x):x + rw]
        if crop.size >= 400:
            gray = crop

    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean())
    contrast = float(gray.std())
    clipped = float(((gray <= 2) | (gray >= 253)).mean())

    reasons = []
    if w < th.min_width or h < th.min_height:
        reasons.append(f"resolution too low ({w}x{h})")
    if sharp < th.min_sharpness:
        reasons.append(f"image looks blurry (sharpness {sharp:.0f})")
    if bright < th.min_brightness:
        reasons.append(f"too dark (mean {bright:.0f})")
    if bright > th.max_brightness:
        reasons.append(f"too bright (mean {bright:.0f})")
    if contrast < th.min_contrast:
        reasons.append(f"low contrast (std {contrast:.0f})")
    if clipped > th.max_clipped_frac:
        reasons.append(f"{clipped*100:.0f}% of pixels clipped (glare/shadow)")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "metrics": {"width": w, "height": h, "sharpness": round(sharp, 1),
                    "brightness": round(bright, 1), "contrast": round(contrast, 1),
                    "clipped_frac": round(clipped, 4), "measured_on": "roi" if roi else "full"},
    }
