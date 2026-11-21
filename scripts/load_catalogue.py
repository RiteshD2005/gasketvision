"""Load the gasket catalogue (catalogue/gaskets.csv) into the database.

    python scripts/load_catalogue.py                 # add/update all rows from the CSV
    python scripts/load_catalogue.py --drop-unused   # also delete old types without photos (G1/G2/G3)

Edit catalogue/gaskets.csv in Excel/Notepad (fix a part number, add OD/ID, tolerance) and run it again.
Rows with needs_verify=1 were hard to read on the handwritten sheet - check them against the real part."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gasketvision import db, services

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=None)
ap.add_argument("--drop-unused", action="store_true")
a = ap.parse_args()
db.init_db(seed_specs=False)
with db.session() as c:
    r = services.load_catalogue(c, a.csv, a.drop_unused)
    rows = c.execute("SELECT * FROM specs ORDER BY material, category").fetchall()
print(f"Loaded {r['loaded']} gasket types. Removed unused: {r['dropped'] or 'none'}."
      + (f" Kept (have photos): {r['kept_in_use']}" if r["kept_in_use"] else ""))
print(f"\n{'code':5} {'part no':15} {'material':17} {'customer':8} {'thick':>6}  check?")
for x in rows:
    print(f"{x['category']:5} {x['part_no'] or '-':15} {x['material'] or '-':17} {x['customer'] or '-':8} "
          f"{x['thickness_mm'] or 0:6.2f}  {'VERIFY' if x['needs_verify'] else ''}")
