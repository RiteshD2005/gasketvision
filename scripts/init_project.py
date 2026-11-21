"""Create folders + database + default spec rows.   python scripts/init_project.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gasketvision import config, db

config.ensure_dirs()
db.init_db()
with db.session() as c:
    rows = c.execute("SELECT * FROM specs").fetchall()
print(f"Database ready at {config.DB_PATH}")
print(f"{len(rows)} gasket types loaded from catalogue/gaskets.csv (edit the CSV, then run scripts/load_catalogue.py):")
for r in rows:
    print(f"   {r['category']:5} {r['part_no'] or '-':15} {r['material'] or '-':16} {r['thickness_mm']} mm"
          + ("   <- VERIFY" if r["needs_verify"] else ""))
