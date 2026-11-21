"""Assign train/val/test to every photo.   python scripts/make_split.py --source real

--group-by auto (default):
  * session - when each gasket type has ONE physical sample (your case now): whole capture sessions go to
              train, val or test, so test photos come from a sitting (light/background/day) never seen in training.
  * stack   - when you have several physical stacks/samples per type (paper's 70/15/15 by physical stack).
Existing assignments are FROZEN; re-running only assigns new photos. --reshuffle discards the old split
(only before you have looked at any test results). --source synthetic is for smoke tests only."""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gasketvision import config, db, splits

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["real", "synthetic"], default="real")
ap.add_argument("--group-by", choices=["auto", "stack", "session"], default="auto")
ap.add_argument("--seed", type=int, default=config.SEED)
ap.add_argument("--reshuffle", action="store_true", help="discard the existing split (dangerous after evaluation)")
a = ap.parse_args()

db.init_db()
with db.session() as c:
    if not c.execute("SELECT COUNT(*) FROM stacks WHERE source=?", (a.source,)).fetchone()[0]:
        sys.exit(f"No '{a.source}' photos in the database yet.")
    if a.reshuffle:
        print("WARNING: --reshuffle discards the previous split. Never do this after reading test results.")
    mode, warns, n = splits.assign_image_splits(c, a.source, a.group_by, a.seed, a.reshuffle)
    problems = splits.verify_no_leakage(c, a.source, mode)
    rows = c.execute("""SELECT i.split, s.category, COUNT(*) AS images, COUNT(DISTINCT i.session_id) AS sessions
                        FROM images i JOIN stacks s USING(stack_id) WHERE s.source=?
                        GROUP BY i.split, s.category ORDER BY s.category, i.split""", (a.source,)).fetchall()
    out = c.execute("""SELECT i.image_id, i.path, s.category, i.session_id, i.split FROM images i
                       JOIN stacks s USING(stack_id) WHERE s.source=? ORDER BY i.image_id""", (a.source,)).fetchall()

print(f"Split grouped by: {mode.upper()}   ({n['kept']} photos kept their split, {n['new']} newly assigned)")
print(f"{'type':8} {'split':6} {'photos':>6} {'sessions':>8}")
for r in rows:
    print(f"{r['category']:8} {r['split'] or '-':6} {r['images']:6} {r['sessions']:8}")
for w in warns:
    print("WARNING:", w)
for p in problems:
    print("PROBLEM:", p)
config.ensure_dirs()
f = config.REPORTS_DIR / f"split_{a.source}.csv"
with open(f, "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["image_id", "path", "category", "session_id", "split"])
    wr.writerows([tuple(r) for r in out])
print("Saved", f)
