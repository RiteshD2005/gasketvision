"""SQLite layer. One database holds specs, stacks, images and (later) predictions/results.

Design rule from the paper review: every table/figure in the final report is computed from the
`results` table (one source of truth), so numbers cannot contradict each other.
"""
import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from . import config

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS specs (
    category         TEXT PRIMARY KEY,   -- short code used as the class label, e.g. SS1, PA4
    description      TEXT,
    material         TEXT,
    outer_diam_mm    REAL,               -- optional (many gaskets are not plain rings)
    inner_diam_mm    REAL,               -- optional
    thickness_mm     REAL,               -- single-gasket thickness (sheet column THICKNESS)
    reference_qty    INTEGER,            -- expected standard stack quantity (optional)
    part_no          TEXT,               -- customer part number from the sheet
    customer         TEXT,
    thickness_tol_mm REAL,               -- sheet column 'Tolerance of Thickness' (empty for now)
    shape            TEXT,               -- optional free text: ring / irregular / with bolt holes ...
    needs_verify     INTEGER NOT NULL DEFAULT 0,   -- 1 = transcription uncertain, check the real part
    active           INTEGER NOT NULL DEFAULT 1,   -- 1 = active in current phase, 0 = on hold
    notes            TEXT
);

CREATE TABLE IF NOT EXISTS stacks (
    stack_id     TEXT PRIMARY KEY,   -- physical stack identity (the split unit)
    session_id   TEXT NOT NULL,      -- capture session (lighting/background/day)
    category     TEXT NOT NULL,
    true_count   INTEGER NOT NULL,   -- verified by physically counting
    source       TEXT NOT NULL CHECK (source IN ('real','synthetic')),
    split        TEXT CHECK (split IN ('train','val','test')),
    notes        TEXT,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    image_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    stack_id     TEXT NOT NULL REFERENCES stacks(stack_id) ON DELETE CASCADE,
    path         TEXT NOT NULL UNIQUE,      -- relative to project root
    width        INTEGER,
    height       INTEGER,
    roi_json     TEXT,                      -- [x, y, w, h] of stack ROI, filled by ROI tool
    quality_json TEXT,
    quality_ok   INTEGER,
    sha1         TEXT,                      -- file hash: blocks the same photo being saved twice
    session_id   TEXT,                      -- capture session of THIS photo (lighting/background/day)
    split        TEXT CHECK (split IN ('train','val','test')),   -- per photo (see splits.py)
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS results (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id         INTEGER REFERENCES images(image_id) ON DELETE SET NULL,
    image_path       TEXT,
    category_source  TEXT NOT NULL DEFAULT 'manual',   -- 'manual' (operator dropdown) | 'auto' (future classifier)
    pred_category    TEXT,                  -- category used for this result (manual choice or classifier output)
    category_conf    REAL,                  -- NULL for manual selection
    pred_count       INTEGER,
    count_conf       REAL,
    height_count     INTEGER,               -- thickness-based cross-check estimate
    flag_reason      TEXT,                  -- NULL when no review needed
    needs_review     INTEGER NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'auto_estimated'
                     CHECK (status IN ('auto_estimated','manually_verified')),
    final_category   TEXT,                  -- operator-corrected values (if any)
    final_count      INTEGER,
    latency_ms       REAL,
    model_version    TEXT,
    created_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_stacks_split ON stacks(split);
CREATE INDEX IF NOT EXISTS idx_images_stack ON images(stack_id);
"""
POST_MIGRATION = """
CREATE INDEX IF NOT EXISTS idx_images_sha1 ON images(sha1);
CREATE INDEX IF NOT EXISTS idx_images_split ON images(split);
"""
CATALOGUE_CSV = config.ROOT / "catalogue" / "gaskets.csv"
SPEC_COLS = ("category", "description", "material", "outer_diam_mm", "inner_diam_mm", "thickness_mm",
             "reference_qty", "part_no", "customer", "thickness_tol_mm", "shape", "needs_verify", "notes")
_NUM = {"outer_diam_mm": float, "inner_diam_mm": float, "thickness_mm": float, "thickness_tol_mm": float,
        "reference_qty": int, "needs_verify": int}

_HEADER_ALIASES = {"verify": "needs_verify", "needs_verification": "needs_verify", "note": "notes",
                   "code": "category", "part_number": "part_no", "partno": "part_no",
                   "thickness": "thickness_mm", "tolerance": "thickness_tol_mm", "thickness_tol": "thickness_tol_mm",
                   "od": "outer_diam_mm", "outer_diam": "outer_diam_mm", "id": "inner_diam_mm",
                   "inner_diam": "inner_diam_mm", "std_qty": "reference_qty"}
_TRUE = {"1", "yes", "y", "true", "x"}


def _norm_header(h: str) -> str:
    """'Part_no' / 'Part No' / ' VERIFY ' -> 'part_no' / 'part_no' / 'needs_verify'."""
    k = (h or "").strip().lower().replace(" ", "_").replace("-", "_").replace(".", "")
    return _HEADER_ALIASES.get(k, k)


def read_catalogue(path: Optional[Path] = None) -> list:
    """Gasket catalogue CSV (one row per gasket type) -> list of dicts. Empty cells become None.
    Header names are matched case-insensitively (Category / Part_no / Verify / Note all work)."""
    path = Path(path or CATALOGUE_CSV)
    if not path.is_file():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        unknown = [h for h in (reader.fieldnames or []) if _norm_header(h) not in SPEC_COLS]
        if "category" not in {_norm_header(h) for h in (reader.fieldnames or [])}:
            raise ValueError(f"{path.name}: no 'Category' column found (headers: {reader.fieldnames})")
        for line, raw in enumerate(reader, start=2):
            r = {_norm_header(k): (v or "").strip() for k, v in raw.items() if k is not None}
            row = {}
            for k in SPEC_COLS:
                v = r.get(k, "")
                if k == "needs_verify":
                    row[k] = 1 if v.lower() in _TRUE else 0
                elif k in _NUM:
                    try:
                        row[k] = _NUM[k](v) if v else None
                    except ValueError:
                        raise ValueError(f"{path.name} line {line}: '{v}' in column {k} is not a number")
                else:
                    row[k] = v or None
            if row["category"]:
                rows.append(row)
    if unknown:
        print(f"note: ignored unknown column(s) in {path.name}: {unknown}")
    return rows


def upsert_spec_row(c: sqlite3.Connection, row: dict) -> None:
    cols = [k for k in SPEC_COLS if k in row]
    c.execute(f"INSERT INTO specs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))}) "
              f"ON CONFLICT(category) DO UPDATE SET " +
              ",".join(f"{k}=excluded.{k}" for k in cols if k != "category"),
              [row[k] for k in cols])


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Optional[Path] = None) -> sqlite3.Connection:
    config.ensure_dirs()
    conn = sqlite3.connect(str(path or config.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Optional[Path] = None, seed_specs: bool = True) -> None:
    with session(path) as c:
        c.executescript(SCHEMA)
        _migrate(c)
        c.executescript(POST_MIGRATION)
        if seed_specs and c.execute("SELECT COUNT(*) FROM specs").fetchone()[0] == 0:
            for row in read_catalogue():
                upsert_spec_row(c, row)


def _migrate(c: sqlite3.Connection) -> None:
    """Upgrade databases created by earlier parts (keeps your data)."""
    cols = {r["name"] for r in c.execute("PRAGMA table_info(results)")}
    if "category_source" not in cols:
        c.execute("ALTER TABLE results ADD COLUMN category_source TEXT NOT NULL DEFAULT 'manual'")
    cols = {r["name"] for r in c.execute("PRAGMA table_info(images)")}
    for col, typ in (("sha1", "TEXT"), ("session_id", "TEXT"),
                     ("split", "TEXT CHECK (split IN ('train','val','test'))")):
        if col not in cols:
            c.execute(f"ALTER TABLE images ADD COLUMN {col} {typ}")
    c.execute("""UPDATE images SET session_id=(SELECT s.session_id FROM stacks s WHERE s.stack_id=images.stack_id)
                 WHERE session_id IS NULL""")
    cols = {r["name"] for r in c.execute("PRAGMA table_info(specs)")}
    for col, typ in (("part_no", "TEXT"), ("customer", "TEXT"), ("thickness_tol_mm", "REAL"), ("shape", "TEXT"),
                     ("needs_verify", "INTEGER NOT NULL DEFAULT 0"),
                     ("active", "INTEGER NOT NULL DEFAULT 1"),
                     ("notes", "TEXT")):
        if col not in cols:
            c.execute(f"ALTER TABLE specs ADD COLUMN {col} {typ}")


def upsert_stack(c: sqlite3.Connection, stack_id: str, session_id: str, category: str,
                 true_count: int, source: str, notes: str = "") -> None:
    c.execute(
        """INSERT INTO stacks (stack_id, session_id, category, true_count, source, notes, created_at)
           VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(stack_id) DO UPDATE SET
             category=excluded.category,
             true_count=excluded.true_count, notes=excluded.notes""",
        (stack_id, session_id, category, int(true_count), source, notes, now()),
    )


def add_image(c: sqlite3.Connection, stack_id: str, rel_path: str, width: int, height: int,
              quality: Optional[dict] = None, roi: Optional[list] = None,
              sha1: Optional[str] = None, session_id: Optional[str] = None) -> Optional[int]:
    """Insert one image row. Returns its id, or None if this path is already registered."""
    if c.execute("SELECT 1 FROM images WHERE path=?", (rel_path,)).fetchone():
        return None
    cur = c.execute(
        """INSERT INTO images
           (stack_id, path, width, height, roi_json, quality_json, quality_ok, sha1, session_id, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (stack_id, rel_path, width, height,
         json.dumps(roi) if roi else None,
         json.dumps(quality) if quality else None,
         (1 if quality.get("ok") else 0) if quality else None,
         sha1, session_id or c.execute("SELECT session_id FROM stacks WHERE stack_id=?",
                                       (stack_id,)).fetchone()[0], now()),
    )
    return cur.lastrowid


def get_spec(c: sqlite3.Connection, category: str) -> Optional[sqlite3.Row]:
    return c.execute("SELECT * FROM specs WHERE category=?", (category,)).fetchone()


def list_specs(c: sqlite3.Connection, active_only: bool = False) -> list[sqlite3.Row]:
    where = "WHERE active = 1" if active_only else ""
    return c.execute(f"SELECT * FROM specs {where} ORDER BY active DESC, material, category").fetchall()