"""Generate SYNTHETIC smoke-test data.  python scripts/make_synthetic.py --per-category 12"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gasketvision import db, synth

ap = argparse.ArgumentParser()
ap.add_argument("--per-category", type=int, default=12, help="stacks per category")
ap.add_argument("--images-per-stack", type=int, default=3)
a = ap.parse_args()
db.init_db()
out = synth.generate_dataset(a.per_category, a.images_per_stack)
print("Created", out, "- tagged source='synthetic'. NEVER use for reported results.")
