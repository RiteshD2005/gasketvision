"""Run:  python -m pytest -q   (or: python tests/test_part1.py)"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from gasketvision import db, quality, splits, synth


def test_split_is_grouped_and_stratified():
    stacks = [{"stack_id": f"{c}-{i}", "session_id": f"S{i%4}", "category": c}
              for c in "ABC" for i in range(20)]
    a, w = splits.split_stacks(stacks)
    assert len(a) == 60
    for c in "ABC":                                  # each class in every split
        got = {a[f"{c}-{i}"] for i in range(20)}
        assert got == {"train", "val", "test"}
    n = {s: sum(v == s for v in a.values()) for s in ("train", "val", "test")}
    assert n["train"] == 42 and n["val"] == 9 and n["test"] == 9


def test_session_split_keeps_sessions_together():
    stacks = [{"stack_id": f"X{i}", "session_id": f"S{i%10}", "category": "A"} for i in range(100)]
    a, _ = splits.split_stacks(stacks, group_by="session")
    for s in range(10):
        assert len({a[f"X{i}"] for i in range(100) if i % 10 == s}) == 1


def test_quality_rejects_blur_and_dark():
    rng = np.random.default_rng(0)
    sharp = (rng.random((600, 800, 3)) * 255).astype(np.uint8)
    assert quality.assess(sharp)["ok"]
    import cv2
    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)
    assert not quality.assess(blurry)["ok"]
    assert not quality.assess(np.zeros((600, 800, 3), np.uint8))["ok"]


def test_synth_and_db_roundtrip(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    p = tmp / "t.db"
    db.init_db(p)
    with db.session(p) as c:
        spec = dict(db.get_spec(c, "RU1"))
        img = synth.render_stack(spec, 7, np.random.default_rng(1))
        assert img.shape == (600, 800, 3)
        db.upsert_stack(c, "S1", "sess", "RU1", 7, "synthetic")
        db.add_image(c, "S1", "x.jpg", 800, 600)
        assert c.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
