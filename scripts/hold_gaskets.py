"""Mark selected gaskets as on-hold (active = 0) in SQLite with automatic backup."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

DEFAULT_HOLD_CODES = ("SS1", "SS2", "SS3", "RCS1")


def find_database(project_root: Path) -> Path:
    for candidate in (
        project_root / "data" / "gasketvision.db",
        project_root / "gasketvision.db",
    ):
        if candidate.is_file():
            return candidate
    for pattern in ("data/*.db", "data/*.sqlite*", "*.db", "*.sqlite*"):
        for path in project_root.glob(pattern):
            if "backup" not in path.name.lower() and path.is_file():
                return path
    raise FileNotFoundError(f"Could not find SQLite database in {project_root}")


def backup_database(db_path: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_dir / f"{db_path.stem}_before_hold_{stamp}{db_path.suffix}"
    shutil.copy2(db_path, backup_path)
    if not backup_path.exists() or backup_path.stat().st_size != db_path.stat().st_size:
        raise RuntimeError(f"Backup verification failed: {backup_path}")
    return backup_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Put selected gasket codes on hold (active=0).")
    parser.add_argument(
        "--codes",
        nargs="+",
        default=list(DEFAULT_HOLD_CODES),
        help="Gasket categories to mark on hold (default: SS1 SS2 SS3 RCS1)",
    )
    parser.add_argument(
        "--release-all",
        action="store_true",
        help="Re-activate all gaskets (set active=1 for every row)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    db_path = find_database(project_root)
    backup_path = backup_database(db_path, db_path.parent / "backups")
    print(f"Database : {db_path}")
    print(f"Backup   : {backup_path}")

    hold_set = {c.strip().upper() for c in args.codes}

    with sqlite3.connect(db_path) as conn:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(specs)").fetchall()]
        if "active" not in cols:
            conn.execute("ALTER TABLE specs ADD COLUMN active INTEGER NOT NULL DEFAULT 1")
            print("Added 'active' column to 'specs'.")

        conn.execute("UPDATE specs SET active = 1")
        if not args.release_all:
            for code in sorted(hold_set):
                cur = conn.execute(
                    "UPDATE specs SET active = 0 WHERE UPPER(TRIM(category)) = ?",
                    (code,),
                )
                if cur.rowcount == 0:
                    print(f"WARNING: Gasket category '{code}' not found in 'specs'.")
        conn.commit()

        photo_counts = dict(
            conn.execute(
                """SELECT UPPER(TRIM(s.category)), COUNT(i.image_id)
                   FROM stacks s
                   LEFT JOIN images i ON i.stack_id = s.stack_id
                   WHERE s.source = 'real'
                   GROUP BY UPPER(TRIM(s.category))"""
            ).fetchall()
        )

        rows = conn.execute(
            """SELECT category, active, part_no, material
               FROM specs
               ORDER BY active DESC, material, category"""
        ).fetchall()

    print("\nCODE   STATUS        PHOTOS   DETAILS")
    print("-" * 60)
    for category, active, part_no, material in rows:
        code = str(category).strip().upper()
        status = "ACTIVE (1)" if int(active) == 1 else "ON HOLD (0)"
        photos = photo_counts.get(code, 0)
        details = " | ".join(str(x) for x in (part_no, material) if x)
        print(f"{code:<6} {status:<13} {photos:<8} {details}")


if __name__ == "__main__":
    main()