"""Move specific mislabelled images to SI3-001 on disk and in SQLite (with DB backup)."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEST_STACK_ID = "GR2-001"
DEST_CATEGORY = "GR2"

TARGET_PATHS = [
    r"data\real\GR1-001\20261121-151335-31.jpg",
    r"data\real\GR1-001\20261121-151342-32.jpg"
]


def norm_rel_path(raw: str) -> str:
    return raw.strip().replace("\\", "/").lstrip("./")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "data" / "gasketvision.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found at {db_path}")

    # 1. Backup database before modifying
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"gasketvision_before_move_{stamp}.db"
    shutil.copy2(db_path, backup_path)
    print(f"Database backup : {backup_path}\n")

    dest_folder = project_root / "data" / "real" / DEST_STACK_ID
    dest_folder.mkdir(parents=True, exist_ok=True)

    moved_count = 0
    touched_source_stacks: set[str] = set()

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        # Ensure destination stack SI3-001 exists and belongs to SI3
        dest_stack = conn.execute(
            "SELECT category, true_count, source FROM stacks WHERE stack_id = ?",
            (DEST_STACK_ID,),
        ).fetchone()

        if dest_stack is not None:
            cat, qty, src = dest_stack
            if cat != DEST_CATEGORY or int(qty) != 1 or src != "real":
                raise RuntimeError(
                    f"Destination stack '{DEST_STACK_ID}' has unexpected metadata: "
                    f"category={cat}, true_count={qty}, source={src}"
                )
        else:
            first_sess = "S-20261121"
            for raw_path in TARGET_PATHS:
                r = conn.execute(
                    "SELECT session_id FROM images WHERE path = ?",
                    (norm_rel_path(raw_path),),
                ).fetchone()
                if r and r[0]:
                    first_sess = r[0]
                    break
            now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn.execute(
                """INSERT INTO stacks (stack_id, session_id, category, true_count, source, notes, created_at)
                   VALUES (?, ?, ?, 1, 'real', '', ?)""",
                (DEST_STACK_ID, first_sess, DEST_CATEGORY, now_utc),
            )
            print(f"Created destination stack '{DEST_STACK_ID}' (category={DEST_CATEGORY}).")

        for raw_path in TARGET_PATHS:
            rel_path = norm_rel_path(raw_path)
            row = conn.execute(
                "SELECT image_id, stack_id, session_id FROM images WHERE path = ?",
                (rel_path,),
            ).fetchone()

            if row is None:
                print(f"[NOT IN DB] {rel_path}")
                continue

            image_id, old_stack_id, session_id = row
            if old_stack_id == DEST_STACK_ID:
                print(f"[SKIP]      image_id={image_id} already in {DEST_STACK_ID}")
                continue

            src_file = project_root / Path(rel_path)
            if not src_file.is_file():
                print(f"[MISSING]   File not found on disk: {src_file}")
                continue

            # Keep original filename unless a collision exists in SI3-001
            dest_name = src_file.name
            dst_file = dest_folder / dest_name
            idx = 1
            while dst_file.exists():
                dest_name = f"{src_file.stem}-m{idx}{src_file.suffix}"
                dst_file = dest_folder / dest_name
                idx += 1

            new_rel_path = f"data/real/{DEST_STACK_ID}/{dest_name}"

            shutil.move(str(src_file), str(dst_file))
            try:
                conn.execute(
                    "UPDATE images SET stack_id = ?, path = ? WHERE image_id = ?",
                    (DEST_STACK_ID, new_rel_path, image_id),
                )
            except Exception:
                shutil.move(str(dst_file), str(src_file))
                raise

            touched_source_stacks.add(old_stack_id)
            moved_count += 1
            print(f"[MOVED]     image_id={image_id} | {old_stack_id} -> {DEST_STACK_ID} | {dest_name} (session={session_id})")

        # Remove any source stack left with zero images
        for old_sid in sorted(touched_source_stacks):
            rem = conn.execute(
                "SELECT COUNT(*) FROM images WHERE stack_id = ?", (old_sid,)
            ).fetchone()[0]
            if rem == 0:
                conn.execute("DELETE FROM stacks WHERE stack_id = ?", (old_sid,))
                print(f"Removed empty source stack '{old_sid}'.")

        conn.commit()

        summary = conn.execute(
            """SELECT s.category, COUNT(i.image_id)
               FROM stacks s
               LEFT JOIN images i ON i.stack_id = s.stack_id
               WHERE s.source = 'real' AND s.category IN ('PA4', 'RU2', 'SI3')
               GROUP BY s.category
               ORDER BY s.category"""
        ).fetchall()

    print(f"\nDone. Moved {moved_count} image(s) to {DEST_STACK_ID}.")
    print("Updated target photo counts:", ", ".join(f"{c}: {n}" for c, n in summary))


if __name__ == "__main__":
    main()