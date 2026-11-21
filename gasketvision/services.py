"""Business logic for data collection (no web framework here, so it is unit-testable)."""
import hashlib
import json
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import config, db, quality

_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
MAX_COUNT = 500
TARGET_CATEGORIES = ("PA4", "RU2", "SI3")


class ValidationError(ValueError):
    """Bad user input -> HTTP 422/409 in the API layer."""


def _check_id(value: str, what: str) -> str:
    value = (value or "").strip()
    if not _ID_RE.match(value):
        raise ValidationError(f"{what} may only contain letters, digits, '_' and '-' (max 64 chars).")
    return value


def next_stack_id(conn: sqlite3.Connection, category: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9]+", "", category.split("_")[0]) or "STK"
    rows = conn.execute("SELECT stack_id FROM stacks WHERE stack_id LIKE ?", (prefix + "-%",)).fetchall()
    nums = []
    for r in rows:
        m = re.match(rf"^{re.escape(prefix)}-(\d+)$", r["stack_id"])
        if m:
            nums.append(int(m.group(1)))
    return f"{prefix}-{(max(nums) + 1 if nums else 1):03d}"


def upsert_spec(conn, category, description, material, od, idm, thickness, ref_qty, *,
                part_no=None, customer=None, thickness_tol=None, shape=None, needs_verify=0, notes=None) -> None:
    """Add/update one gasket type. Diameters are optional (many gaskets are not plain rings)."""
    category = _check_id(category, "Gasket code")
    if thickness is None or thickness <= 0:
        raise ValidationError("thickness must be a positive number (mm).")
    for name, v in (("outer diameter", od), ("inner diameter", idm), ("thickness tolerance", thickness_tol)):
        if v is not None and v < 0:
            raise ValidationError(f"{name} cannot be negative.")
    od, idm = (od or None), (idm or None)
    if od and idm and idm >= od:
        raise ValidationError("Inner diameter must be smaller than outer diameter.")
    db.upsert_spec_row(conn, {
        "category": category, "description": description or "", "material": material or "",
        "outer_diam_mm": od, "inner_diam_mm": idm, "thickness_mm": thickness, "reference_qty": ref_qty,
        "part_no": (part_no or "").strip() or None, "customer": (customer or "").strip() or None,
        "thickness_tol_mm": thickness_tol, "shape": shape or None,
        "needs_verify": 1 if needs_verify else 0, "notes": notes or None})


def load_catalogue(conn, path=None, drop_unused: bool = False) -> dict:
    """Insert/update every row of catalogue/gaskets.csv. drop_unused also deletes types that are
    not in the CSV and have no photos (e.g. the old G1/G2/G3 placeholders)."""
    try:
        rows = db.read_catalogue(path)
    except ValueError as e:
        raise ValidationError(str(e))
    if not rows:
        raise ValidationError(f"No rows found in {path or db.CATALOGUE_CSV}")
    for r in rows:
        _check_id(r["category"], "Gasket code")
        db.upsert_spec_row(conn, r)
    dropped, kept = [], []
    if drop_unused:
        codes = {r["category"] for r in rows}
        for (cat,) in conn.execute("SELECT category FROM specs").fetchall():
            if cat in codes:
                continue
            used = conn.execute("SELECT COUNT(*) FROM stacks WHERE category=?", (cat,)).fetchone()[0]
            if used:
                kept.append(cat)
            else:
                conn.execute("DELETE FROM specs WHERE category=?", (cat,))
                dropped.append(cat)
    return {"loaded": len(rows), "dropped": dropped, "kept_in_use": kept}


def suggest_sample_id(conn: sqlite3.Connection, category: str, single: bool) -> str:
    """Single-gasket mode: reuse the one physical sample of this type (photos from many sessions belong
    to the SAME physical gasket). Stack mode: always a new stack ID."""
    if single:
        r = conn.execute("""SELECT stack_id FROM stacks WHERE category=? AND source='real' AND true_count=1
                            ORDER BY stack_id LIMIT 1""", (category,)).fetchone()
        if r:
            return r["stack_id"]
    return next_stack_id(conn, category)


def _validate_roi(roi, w: int, h: int):
    if roi in (None, "", []):
        return None
    if isinstance(roi, str):
        try:
            roi = json.loads(roi)
        except json.JSONDecodeError:
            raise ValidationError("ROI is not valid JSON.")
    if not (isinstance(roi, (list, tuple)) and len(roi) == 4):
        raise ValidationError("ROI must be [x, y, width, height].")
    x, y, rw, rh = [int(round(float(v))) for v in roi]
    x, y = max(0, x), max(0, y)
    rw, rh = min(rw, w - x), min(rh, h - y)
    if rw < 20 or rh < 20:
        raise ValidationError("ROI is too small (min 20x20 px).")
    return [x, y, rw, rh]


def save_capture(conn: sqlite3.Connection, *, data: bytes, filename: str, category: str,
                 true_count: int, stack_id: str, session_id: str, notes: str = "",
                 roi=None, force: bool = False) -> dict:
    """Validate, quality-check and store one labelled photo of a physical stack."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValidationError("Could not read the image (unsupported or corrupt file).")
    h, w = img.shape[:2]

    if db.get_spec(conn, category) is None:
        raise ValidationError(f"Unknown gasket type '{category}'. Add it in the Gasket types tab.")
    try:
        true_count = int(true_count)
    except (TypeError, ValueError):
        raise ValidationError("Count must be a whole number.")
    if not 1 <= true_count <= MAX_COUNT:
        raise ValidationError(f"Count must be between 1 and {MAX_COUNT}.")
    stack_id = _check_id(stack_id, "Stack ID")
    session_id = _check_id(session_id, "Session ID")
    roi = _validate_roi(roi, w, h)

    existing = conn.execute("SELECT category, true_count, source FROM stacks WHERE stack_id=?",
                            (stack_id,)).fetchone()
    if existing:
        if existing["source"] != "real":
            raise ValidationError(f"Stack ID '{stack_id}' belongs to synthetic data; pick another.")
        if existing["category"] != category or existing["true_count"] != true_count:
            raise ValidationError(
                f"Stack '{stack_id}' already exists as {existing['category']} x{existing['true_count']}. "
                f"A physical stack has one true label - use a new Stack ID for a different stack.")

    sha1 = hashlib.sha1(data).hexdigest()
    dup = conn.execute("SELECT image_id, stack_id FROM images WHERE sha1=?", (sha1,)).fetchone()
    if dup:
        raise ValidationError(f"This exact photo is already saved (image #{dup['image_id']}, stack "
                              f"{dup['stack_id']}). Take a new photo instead of re-uploading.")

    q = quality.assess(img, roi=roi)
    if not q["ok"] and not force:
        return {"saved": False, "quality": q}

    ext = Path(filename or "").suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        ext, data = ".jpg", cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    folder = config.REAL_DIR / stack_id
    folder.mkdir(parents=True, exist_ok=True)
    i = len(list(folder.glob("*"))) + 1
    while True:                                   # never overwrite an existing photo
        dest = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{i:02d}{ext}"
        if not dest.exists():
            break
        i += 1
    dest.write_bytes(data)
    try:
        db.upsert_stack(conn, stack_id, session_id, category, true_count, "real", notes or "")
        image_id = db.add_image(conn, stack_id, dest.relative_to(config.ROOT).as_posix(), w, h, q,
                                roi=roi, sha1=sha1, session_id=session_id)
    except Exception:
        dest.unlink(missing_ok=True)              # no orphan files if the database write fails
        raise
    n_img = conn.execute("SELECT COUNT(*) FROM images WHERE stack_id=?", (stack_id,)).fetchone()[0]
    return {"saved": True, "image_id": image_id, "quality": q, "forced": bool(not q["ok"]),
            "stack_id": stack_id, "images_in_stack": n_img}


def dataset_summary(conn: sqlite3.Connection) -> dict:
    """What have we collected, and where are the gaps? (real data only)"""
    spec_active = {
        r["category"]: int(r["active"])
        for r in conn.execute("SELECT category, active FROM specs").fetchall()
    }
    three_gasket_mode = all(t in spec_active for t in TARGET_CATEGORIES)

    cats = defaultdict(lambda: {"stacks": 0, "images": 0, "counts": defaultdict(int), "sessions": set(),
                                "splits": defaultdict(int)})
    for r in conn.execute("""SELECT s.category, s.stack_id, s.true_count,
                             (SELECT COUNT(*) FROM images i WHERE i.stack_id=s.stack_id) AS n_img
                             FROM stacks s WHERE s.source='real'"""):
        c = cats[r["category"]]
        c["stacks"] += 1
        c["images"] += r["n_img"]
        c["counts"][r["true_count"]] += 1
    for r in conn.execute("""SELECT s.category, i.session_id, i.split FROM images i JOIN stacks s USING(stack_id)
                             WHERE s.source='real'"""):
        cats[r["category"]]["sessions"].add(r["session_id"])
        cats[r["category"]]["splits"][r["split"] or "unassigned"] += 1
    bad = conn.execute("""SELECT COUNT(*) FROM images i JOIN stacks s USING(stack_id)
                          WHERE s.source='real' AND i.quality_ok=0""").fetchone()[0]
    out, warnings = [], []
    for cat, c in sorted(cats.items(), key=lambda kv: (0 if spec_active.get(kv[0], 1) else 1, kv[0])):
        distinct = sorted(c["counts"])
        single = distinct == [1]
        active = spec_active.get(cat, 1)
        if active == 0:
            role = "hold"
        elif three_gasket_mode and cat not in TARGET_CATEGORIES:
            role = "unknown"
        else:
            role = "target"

        out.append({"category": cat, "active": active, "role": role,
                    "stacks": c["stacks"], "images": c["images"],
                    "sessions": len(c["sessions"]), "distinct_counts": distinct,
                    "count_histogram": {str(k): c["counts"][k] for k in distinct},
                    "mode": "single" if single else "stack", "splits": dict(c["splits"])})

        if active == 0:
            continue        # held gaskets (SS1, SS2, SS3, RCS1) are paused until Phase 2

        if single:          # one physical gasket photographed many times -> identification data
            if three_gasket_mode and role == "unknown":
                if c["images"] < 10:
                    warnings.append(f"{cat} (unknown): {c['images']} photos - aim for 10+ to calibrate unknown rejection.")
            elif three_gasket_mode and role == "target":
                if c["images"] < 40:
                    warnings.append(f"{cat}: {c['images']} photos - aim for 40+ across 4 sessions.")
                if len(c["sessions"]) < 4:
                    warnings.append(f"{cat}: {len(c['sessions'])} session(s) - collect 4 sessions (2 train / 1 val / 1 test).")
            else:
                if c["images"] < 40:
                    warnings.append(f"{cat}: {c['images']} photos - aim for 40+ (8 per session x 5+ sessions).")
                if len(c["sessions"]) < 5:
                    warnings.append(f"{cat}: {len(c['sessions'])} session(s) - the split is by session, so you "
                                    f"need 5+ sessions (different light/background/day) for train/val/test.")
            continue
        if c["stacks"] < 10:
            warnings.append(f"{cat}: only {c['stacks']} stacks - aim for 10+ (30+ for solid statistics).")
        if len(distinct) < 4:
            warnings.append(f"{cat}: only {len(distinct)} distinct stack sizes - collect more sizes "
                            f"so the counter is calibrated across a range.")
        if len(c["sessions"]) < 2:
            warnings.append(f"{cat}: single session - vary lighting/day to test robustness.")
    if bad:
        warnings.append(f"{bad} saved image(s) failed the quality check (forced saves) - consider retaking.")
    return {"categories": out, "warnings": warnings,
            "totals": {"stacks": sum(c["stacks"] for c in out), "images": sum(c["images"] for c in out)}}


def session_progress(conn: sqlite3.Connection, session_id: str) -> list:
    """Photos per active gasket type in one capture session."""
    return [dict(r) for r in conn.execute(
        """SELECT p.category, p.part_no, p.material, p.active,
                  CASE WHEN p.category IN ('PA4','RU2','SI3') THEN 1 ELSE 0 END AS is_target,
                  (SELECT COUNT(*) FROM images i JOIN stacks s USING(stack_id)
                   WHERE s.category=p.category AND s.source='real' AND i.session_id=?) AS n
           FROM specs p
           WHERE p.active = 1
           ORDER BY is_target DESC, p.material, p.category""", (session_id,))]