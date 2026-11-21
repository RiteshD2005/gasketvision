"""Run:  python tests/test_part4_catalogue.py
Gasket catalogue from the VIT trial sheet + single-gasket mode + session-level split."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2, numpy as np
from gasketvision import db, services, splits, synth
from _util import temp_project

CODES = ["SS1", "SS2", "SS3", "RCS1", "GR1", "GR2", "PA1", "PA2", "PA3", "SI1", "SI2", "SI3", "RU1", "RU2", "PA4"]


def _photo(seed):
    img = synth.render_stack({"material": "steel", "thickness_mm": 0.2}, 1, np.random.default_rng(seed), size=(1280, 960))
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_catalogue_seeded_from_sheet():
    with temp_project() as c:
        rows = {r["category"]: dict(r) for r in c.execute("SELECT * FROM specs")}
        assert set(CODES) <= set(rows)
        assert rows["SS3"]["part_no"] == "0305BAZ00720N" and rows["SS3"]["thickness_mm"] == 0.2
        assert rows["GR1"]["customer"] == "A.L." and rows["GR1"]["thickness_mm"] == 1.6
        assert rows["PA4"]["material"] == "Paper" and rows["PA4"]["thickness_mm"] == 1.0
        assert rows["PA3"]["material"] == "Paper(Flexoite)" and rows["SI3"]["part_no"] == "0311BB0010N"
        assert sum(r["needs_verify"] for r in rows.values()) == 0    # reviewed: nothing left to verify
        assert rows["SS1"]["outer_diam_mm"] is None          # no diameters on the sheet -> allowed


def test_header_names_any_case(tmp=None):
    import tempfile
    f = Path(tempfile.mkdtemp()) / "c.csv"
    f.write_text("category,part_no,material,thickness_mm,needs_verify,notes\nX1,P-1,Steel,0.2,1,check\n"
                 "X2,P-2,Steel,0.3,,\n")
    old = {r["category"]: r for r in db.read_catalogue(f)}
    f.write_text("Category, Part No ,MATERIAL,Thickness_mm,Verify,Note\nX1,P-1,Steel,0.2,yes,check\n"
                 "X2,P-2,Steel,0.3\n")                     # short row: missing cells are fine
    new = {r["category"]: r for r in db.read_catalogue(f)}
    assert old == new and new["X1"]["needs_verify"] == 1 and new["X2"]["notes"] is None
    f.write_text("Category,Thickness_mm\nX1,abc\n")
    try:
        db.read_catalogue(f); assert False
    except ValueError as e:
        assert "line 2" in str(e)


def test_drop_unused_placeholders():
    with temp_project() as c:                               # G1_rubber_ring exists but has no photos
        r = services.load_catalogue(c, drop_unused=True)
        assert r["loaded"] == 15 and "G1_rubber_ring" in r["dropped"]


def test_spec_without_diameters_and_single_sample_id():
    with temp_project() as c:
        services.upsert_spec(c, "SS9", "test", "Stainless Steel", None, None, 0.2, None, part_no="X1")
        assert services.suggest_sample_id(c, "SS9", single=True) == "SS9-001"
        services.save_capture(c, data=_photo(1), filename="a.jpg", category="SS9", true_count=1,
                              stack_id="SS9-001", session_id="S1", force=True)
        assert services.suggest_sample_id(c, "SS9", single=True) == "SS9-001"   # same physical piece again
        assert services.suggest_sample_id(c, "SS9", single=False) == "SS9-002"
        services.save_capture(c, data=_photo(2), filename="b.jpg", category="SS9", true_count=1,
                              stack_id="SS9-001", session_id="S2", force=True)
        sess = [r[0] for r in c.execute("SELECT session_id FROM images ORDER BY image_id")]
        assert sess == ["S1", "S2"]                        # session is stored per photo


def test_session_split_single_samples():
    with temp_project() as c:
        k = 0
        for sess in ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]:
            for cat in ("SS1", "PA1", "RU1"):
                for _ in range(2):
                    k += 1
                    services.save_capture(c, data=_photo(100 + k), filename="a.jpg", category=cat, true_count=1,
                                          stack_id=f"{cat}-001", session_id=sess, force=True)
        mode, warns, n = splits.assign_image_splits(c)
        assert mode == "session" and n == {"kept": 0, "new": 42}
        assert splits.verify_no_leakage(c, group_by="session") == []
        per = dict(c.execute("SELECT split, COUNT(DISTINCT session_id) FROM images GROUP BY split").fetchall())
        assert per == {"train": 5, "val": 1, "test": 1}, per
        before = dict(c.execute("SELECT image_id, split FROM images").fetchall())
        for cat in ("SS1", "PA1", "RU1"):                  # a new session later: old photos must not move
            k += 1
            services.save_capture(c, data=_photo(500 + k), filename="a.jpg", category=cat, true_count=1,
                                  stack_id=f"{cat}-001", session_id="S8", force=True)
        mode, _, n = splits.assign_image_splits(c)
        after = dict(c.execute("SELECT image_id, split FROM images").fetchall())
        assert all(after[i] == s for i, s in before.items()) and n["new"] == 3
        assert len({after[i] for i in after if i not in before}) == 1    # whole session in one split


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
