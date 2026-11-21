"""Move specific photos to another sample (and gasket type), on disk AND in the database.

    python scripts/move_photos.py --to SI3-004 PHOTO [PHOTO ...]            # preview, changes nothing
    python scripts/move_photos.py --to SI3-004 PHOTO [PHOTO ...] --apply    # do it (backup made first)

PHOTO = full path, a path relative to the project, or a pattern like "data/real/PA4-001/*.jpg".
Many photos? Put one path per line in a text file and use:  --list photos.txt

The gasket type comes from the sample ID (SI3-004 -> SI3); override with --category.
Each photo is found in the database by its content (SHA-1), so it works even if folders were renamed by hand.
A sample that ends up with no photos is removed from the database, and its folder too if empty.
"""
import argparse
import glob
import hashlib
import shutil
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gasketvision import config, db  # noqa: E402


def sha1_of(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", required=True, help="target sample ID, e.g. SI3-004 (created if new)")
    ap.add_argument("--category", help="gasket code (default: the part of --to before the last '-')")
    ap.add_argument("--list", help="text file with one photo path per line")
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--apply", action="store_true", help="really change things (default: preview only)")
    a = ap.parse_args()

    if not config.DB_PATH.is_file():
        sys.exit(f"No database at {config.DB_PATH} - run this from the project folder.")
    db.init_db(seed_specs=False)
    conn = db.connect()

    target = a.to.strip()
    category = a.category or target.rsplit("-", 1)[0]
    if not conn.execute("SELECT 1 FROM specs WHERE category=?", (category,)).fetchone():
        sys.exit(f"Gasket code '{category}' is not in the catalogue (from sample ID '{target}').")
    existing = conn.execute("SELECT * FROM stacks WHERE stack_id=?", (target,)).fetchone()
    if existing and existing["category"] != category:
        sys.exit(f"Sample {target} already exists as type {existing['category']}, not {category}.")

    # ---------- collect the photo files
    raw = list(a.photos)
    if a.list:
        raw += [ln.strip().strip('"') for ln in Path(a.list).read_text(encoding="utf-8").splitlines() if ln.strip()]
    files, problems = [], []
    for r in raw:
        r = r.strip().strip('"')
        p = Path(r) if Path(r).is_absolute() else config.ROOT / r
        hits = [Path(x) for x in glob.glob(str(p))] if any(ch in r for ch in "*?[") else [p]
        if not hits or not all(h.is_file() for h in hits):
            problems.append(f"file not found: {r}")
            continue
        files += [h.resolve() for h in hits]
    files = sorted(set(files))
    if not files and not problems:
        sys.exit("No photos given.")

    # ---------- match each file to its database row (by content)
    plan = []                                   # (image row, current file, destination)
    dest_dir = config.REAL_DIR / target
    for f in files:
        h = sha1_of(f)
        rows = conn.execute("SELECT i.*, s.category FROM images i JOIN stacks s USING(stack_id) WHERE i.sha1=?",
                            (h,)).fetchall()
        if not rows:                            # very old rows without hash: match by file name
            rows = conn.execute("""SELECT i.*, s.category FROM images i JOIN stacks s USING(stack_id)
                                   WHERE i.path LIKE ?""", ("%/" + f.name,)).fetchall()
        if len(rows) != 1:
            problems.append(f"{f.name}: {'not in the database' if not rows else 'matches several database rows'}")
            continue
        plan.append((dict(rows[0]), f, dest_dir / f.name))

    print(f"Move {len(plan)} photo(s) -> sample {target} (type {category})"
          f"{'' if existing else '  [new sample]'}   ({'APPLY' if a.apply else 'PREVIEW - nothing is changed'})\n")
    for im, f, d in plan:
        print(f"  #{im['image_id']:<5} {im['category']:5} {im['stack_id']:9} {f.name}  ->  {target}/")
    for p in problems:
        print("  PROBLEM:", p)
    if problems:
        sys.exit("\nFix the problems above first (nothing was changed).")
    if not a.apply:
        print("\nLooks right? Run the same command again with --apply")
        return

    # ---------- backup
    bdir = config.DATA_DIR / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    backup = bdir / f"gasketvision-{time.strftime('%Y%m%d-%H%M%S')}.db"
    src = sqlite3.connect(str(config.DB_PATH))
    with sqlite3.connect(str(backup)) as b:
        src.backup(b)
    src.close()
    print(f"\nBackup: {backup.relative_to(config.ROOT)}")

    moved = []
    old_stacks = {im["stack_id"] for im, _, _ in plan}
    try:
        for im, f, d in plan:
            if f != d.resolve():
                d.parent.mkdir(parents=True, exist_ok=True)
                if d.exists():
                    raise RuntimeError(f"{d} already exists - not overwriting")
                shutil.move(str(f), str(d))
                moved.append((f, d))
        if not existing:
            first = plan[0][0]
            conn.execute("""INSERT INTO stacks (stack_id, session_id, category, true_count, source, notes, created_at)
                            VALUES (?,?,?,?,?,?,?)""",
                         (target, first["session_id"] or "unknown", category, 1, "real",
                          f"photos moved here from {', '.join(sorted(old_stacks))}", db.now()))
        for im, f, d in plan:
            rel = d.relative_to(config.ROOT).as_posix()
            conn.execute("UPDATE images SET stack_id=?, path=?, split=NULL WHERE image_id=?",
                         (target, rel, im["image_id"]))
            conn.execute("UPDATE results SET image_path=? WHERE image_id=?", (rel, im["image_id"]))
        emptied = []
        for sid in old_stacks:
            if sid != target and not conn.execute("SELECT 1 FROM images WHERE stack_id=?", (sid,)).fetchone():
                conn.execute("DELETE FROM stacks WHERE stack_id=?", (sid,))
                emptied.append(sid)
        conn.commit()
    except Exception as e:
        conn.rollback()
        for f, d in reversed(moved):
            if d.exists() and not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), str(f))
        sys.exit(f"FAILED, everything was put back: {e}")

    for f, _ in moved:                            # remove folders left empty
        if f.parent.is_dir() and f.parent != config.REAL_DIR and not any(f.parent.iterdir()):
            f.parent.rmdir()
    n = conn.execute("SELECT COUNT(*) FROM images WHERE stack_id=?", (target,)).fetchone()[0]
    print(f"Done. {target} ({category}) now has {n} photos."
          + (f" Removed now-empty sample(s): {', '.join(sorted(emptied))}." if emptied else ""))


if __name__ == "__main__":
    main()