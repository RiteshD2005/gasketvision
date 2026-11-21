"""Fix photos that were saved under the WRONG gasket type.

    python scripts/relabel_category.py --from SI1 --to PA4            # shows the plan, changes nothing
    python scripts/relabel_category.py --from SI1 --to PA4 --apply    # does it (backup made first)

Only one sample of SI1 is wrong? Limit it:  --stacks SI1-002 SI1-003
Some photos in a folder really ARE SI1? Keep them:  --keep-folder data/real/SI1-001

What it does, per sample (stack) of the wrong type:
  * new sample ID: same number with the new code (SI1-002 -> PA4-002); next free number if that ID is taken
  * finds every photo on disk - in the old folder, in a folder you already renamed by hand, or anywhere
    under data/real - and confirms it is the SAME photo by its SHA-1 hash
  * moves the file into data/real/<new ID>/ and updates the database (sample, photos, any results)
  * deletes the old folder only if it ends up empty
A copy of the database is saved to data/backups/ before anything changes.
"""
import argparse
import hashlib
import re
import shutil
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gasketvision import config, db  # noqa: E402


def sha1_of(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", required=True, help="wrong gasket code, e.g. SI1")
    ap.add_argument("--to", dest="dst", required=True, help="correct gasket code, e.g. PA4")
    ap.add_argument("--stacks", nargs="*", help="only these sample IDs (default: all samples of --from)")
    ap.add_argument("--keep-folder", nargs="*", default=[],
                    help="photos currently in these folders are NOT relabelled (they stay --from)")
    ap.add_argument("--apply", action="store_true", help="really change things (default: dry run)")
    a = ap.parse_args()

    if not config.DB_PATH.is_file():
        sys.exit(f"No database at {config.DB_PATH} - run this from the project folder.")
    db.init_db(seed_specs=False)                      # brings an older database up to date first
    conn = db.connect()

    for code in (a.src, a.dst):
        if not conn.execute("SELECT 1 FROM specs WHERE category=?", (code,)).fetchone():
            sys.exit(f"Gasket code '{code}' is not in the catalogue.")
    if a.src == a.dst:
        sys.exit("--from and --to are the same.")

    stacks = [dict(r) for r in conn.execute(
        "SELECT * FROM stacks WHERE category=? AND source='real' ORDER BY stack_id", (a.src,))]
    if a.stacks:
        wanted = set(a.stacks)
        missing = wanted - {s["stack_id"] for s in stacks}
        if missing:
            sys.exit(f"Not samples of {a.src} in the database: {sorted(missing)}")
        stacks = [s for s in stacks if s["stack_id"] in wanted]
    if not stacks:
        sys.exit(f"No photos labelled {a.src} in the database - nothing to do.")

    # ---------- index every photo file under data/real by file name (filenames are timestamps)
    by_name = defaultdict(list)
    for f in config.REAL_DIR.rglob("*"):
        if f.is_file():
            by_name[f.name].append(f)

    # ---------- new sample IDs
    taken = {r[0] for r in conn.execute("SELECT stack_id FROM stacks")}
    def new_id_for(old: str) -> str:
        m = re.search(r"-(\d+)$", old)
        n = int(m.group(1)) if m else 1
        while True:
            cand = f"{a.dst}-{n:03d}"
            if cand not in taken:
                taken.add(cand)
                return cand
            n += 1

    keep_dirs = {(config.ROOT / k).resolve() for k in a.keep_folder}
    plan, problems = [], []
    for s in stacks:
        new_id = new_id_for(s["stack_id"])
        imgs = [dict(r) for r in conn.execute("SELECT * FROM images WHERE stack_id=? ORDER BY image_id",
                                              (s["stack_id"],))]
        moves = []
        for im in imgs:
            name = Path(im["path"]).name
            candidates = [config.ROOT / im["path"]] + [p for p in by_name.get(name, [])]
            found = None
            for c in candidates:
                if c.is_file() and (not im["sha1"] or sha1_of(c) == im["sha1"]):
                    found = c
                    break
            if found is None:
                problems.append(f"photo #{im['image_id']} ({im['path']}) not found on disk")
                continue
            if found.parent.resolve() in keep_dirs:
                continue                             # user says: this one really is --from
            dest = config.REAL_DIR / new_id / name
            moves.append((im, found, dest))
        plan.append((s, new_id, imgs, moves))

    # ---------- show the plan
    print(f"Relabel {a.src} -> {a.dst}   ({'APPLY' if a.apply else 'DRY RUN - nothing is changed'})\n")
    for s, new_id, imgs, moves in plan:
        where = sorted({str(src.parent.relative_to(config.ROOT)) for _, src, _ in moves})
        kept = len(imgs) - len(moves)
        print(f"  {s['stack_id']:10} -> {new_id:10} {len(moves):3} photos   now on disk in: {', '.join(where) or '-'}"
              + (f"   ({kept} kept as {a.src})" if kept else ""))
        old_named = [w for w in where if Path(w).name.startswith(a.src + "-")]
        if len(where) > 1 and old_named:
            print(f"      WARNING: photos of this sample are in more than one folder. If the photos in "
                  f"{old_named[0]} really are {a.src}, add:  --keep-folder {old_named[0]}")
    for p in problems:
        print("  PROBLEM:", p)
    if problems:
        sys.exit("\nFix the problems above first (nothing was changed).")
    if not a.apply:
        print("\nLooks right? Run again with --apply")
        return

    # ---------- backup, then do it
    backup_dir = config.DATA_DIR / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"gasketvision-{time.strftime('%Y%m%d-%H%M%S')}.db"
    conn.commit()
    src_conn = sqlite3.connect(str(config.DB_PATH))
    with sqlite3.connect(str(backup)) as b:
        src_conn.backup(b)
    src_conn.close()
    print(f"\nBackup: {backup.relative_to(config.ROOT)}")

    moved = []                                      # (from, to) so we can undo on error
    try:
        for s, new_id, imgs, moves in plan:
            for im, src, dest in moves:
                if src.resolve() != dest.resolve():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if dest.exists():
                        raise RuntimeError(f"{dest} already exists - not overwriting")
                    shutil.move(str(src), str(dest))
                    moved.append((src, dest))
        conn.execute("PRAGMA foreign_keys = OFF")    # we re-point photos to the new sample row ourselves
        for s, new_id, imgs, moves in plan:
            if not moves:
                continue
            conn.execute("""INSERT INTO stacks (stack_id, session_id, category, true_count, source, split, notes, created_at)
                            VALUES (?,?,?,?,?,?,?,?)""",
                         (new_id, s["session_id"], a.dst, s["true_count"], s["source"], s["split"],
                          ((s["notes"] or "") + f" [relabelled from {s['stack_id']} ({a.src})]").strip(),
                          s["created_at"]))
            for im, src, dest in moves:
                conn.execute("UPDATE images SET stack_id=?, path=? WHERE image_id=?",
                             (new_id, dest.relative_to(config.ROOT).as_posix(), im["image_id"]))
                conn.execute("UPDATE results SET pred_category=? WHERE image_id=? AND pred_category=?",
                             (a.dst, im["image_id"], a.src))
                conn.execute("UPDATE results SET final_category=? WHERE image_id=? AND final_category=?",
                             (a.dst, im["image_id"], a.src))
                conn.execute("UPDATE results SET image_path=? WHERE image_id=?",
                             (dest.relative_to(config.ROOT).as_posix(), im["image_id"]))
            if len(moves) == len(imgs):                  # nothing left -> the old sample row goes
                conn.execute("DELETE FROM stacks WHERE stack_id=?", (s["stack_id"],))
        bad = conn.execute("PRAGMA foreign_key_check").fetchall()
        if bad:
            raise RuntimeError(f"database consistency check failed: {bad[:3]}")
        conn.commit()
    except Exception as e:
        conn.rollback()
        for src, dest in reversed(moved):            # put the files back
            if dest.exists() and not src.exists():
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(src))
        sys.exit(f"FAILED, everything was put back: {e}")
    finally:
        conn.execute("PRAGMA foreign_keys = ON")

    # remove folders that are now empty (the old SI1-xxx ones)
    for s, new_id, imgs, moves in plan:
        for folder in {src.parent for _, src, _ in moves} | {config.REAL_DIR / s["stack_id"]}:
            if folder.is_dir() and folder != config.REAL_DIR and not any(folder.iterdir()):
                folder.rmdir()

    known = {(config.ROOT / r[0]).resolve() for r in conn.execute("SELECT path FROM images")}
    left = sorted(d.name for d in config.REAL_DIR.iterdir() if d.is_dir() and d.name.startswith(a.src + "-")
                  and any(f.is_file() and f.resolve() not in known for f in d.iterdir()))
    n = conn.execute("""SELECT COUNT(*) FROM images i JOIN stacks s USING(stack_id)
                        WHERE s.category=?""", (a.dst,)).fetchone()[0]
    print(f"Done. {a.dst} now has {n} photos in the database.")
    if left:
        print(f"Note: folder(s) {left} still contain files the database does not know about "
              f"- left untouched, check them by hand.")


if __name__ == "__main__":
    main()