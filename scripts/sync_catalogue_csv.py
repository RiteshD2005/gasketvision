"""Restore any missing rows in catalogue/gaskets.csv from data/gasketvision.db."""

from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gasketvision import db

COLS = list(db.SPEC_COLS)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "catalogue" / "gaskets.csv"
    db_path = root / "data" / "gasketvision.db"

    existing = {r["category"]: r for r in db.read_catalogue(csv_path)} if csv_path.is_file() else {}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        db_rows = [dict(r) for r in conn.execute("SELECT * FROM specs ORDER BY rowid")]

    added = []
    for r in db_rows:
        cat = r["category"]
        if cat not in existing:
            existing[cat] = {k: r.get(k) for k in COLS}
            added.append(cat)

    ordered = [existing[r["category"]] for r in db_rows if r["category"] in existing]
    for cat, row in existing.items():
        if all(x["category"] != cat for x in ordered):
            ordered.append(row)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLS)
        writer.writeheader()
        for row in ordered:
            out = {}
            for k in COLS:
                v = row.get(k)
                if k == "needs_verify":
                    out[k] = 1 if v else 0
                else:
                    out[k] = "" if v is None else v
            writer.writerow(out)

    print(f"Synced {csv_path} ({len(ordered)} total rows). Restored: {added or 'none'}")


if __name__ == "__main__":
    main()