"""Run:  python tests/test_part2.py   (tests the data-collection logic; no web server needed)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2, numpy as np
from gasketvision import services, synth
from _util import temp_project


def _jpg(n=6, hard=0.0, blur=False, seed=5):
    spec = {"category": "x", "material": "rubber", "outer_diam_mm": 60, "inner_diam_mm": 40, "thickness_mm": 3}
    img = synth.render_stack(spec, n, np.random.default_rng(seed), hard=hard)
    if blur:
        img = cv2.GaussianBlur(img, (41, 41), 0)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_save_and_quality_gate_and_label_conflict():
    with temp_project() as c:
        kw = dict(filename="a.jpg", category="G1_rubber_ring", stack_id="G1-001", session_id="S-1")
        r = services.save_capture(c, data=_jpg(6, seed=1), true_count=6, roi=[100, 100, 400, 300], **kw)
        assert r["saved"] and r["images_in_stack"] == 1
        assert c.execute("SELECT roi_json FROM images").fetchone()[0] == "[100, 100, 400, 300]"
        assert services.save_capture(c, data=_jpg(6, seed=4), true_count=6, **kw)["images_in_stack"] == 2
        try:                                       # different count for the same stack ID is refused
            services.save_capture(c, data=_jpg(6, seed=7), true_count=7, **kw); assert False
        except services.ValidationError as e:
            assert "already exists" in str(e)
        kw2 = dict(kw, stack_id="G1-002")          # blurry photo rejected unless forced
        assert services.save_capture(c, data=_jpg(5, blur=True), true_count=5, **kw2)["saved"] is False
        assert services.save_capture(c, data=_jpg(5, blur=True), true_count=5, force=True, **kw2)["forced"] is True


def test_duplicate_photo_refused():
    with temp_project() as c:
        data = _jpg(4, seed=9)
        services.save_capture(c, data=data, filename="a.jpg", category="G1_rubber_ring", true_count=4,
                              stack_id="G1-001", session_id="s")
        try:
            services.save_capture(c, data=data, filename="b.jpg", category="G1_rubber_ring", true_count=4,
                                  stack_id="G1-002", session_id="s"); assert False
        except services.ValidationError as e:
            assert "already saved" in str(e)


def test_validation():
    with temp_project() as c:
        base = dict(data=_jpg(), filename="a.jpg", category="G1_rubber_ring", true_count=5,
                    stack_id="S1", session_id="s")
        for bad in (dict(category="nope"), dict(true_count=0), dict(true_count=9999),
                    dict(stack_id="bad id!"), dict(roi=[0, 0, 5, 5]), dict(data=b"not an image")):
            try:
                services.save_capture(c, **{**base, **bad}); assert False, bad
            except services.ValidationError:
                pass


def test_ids_specs_summary():
    with temp_project() as c:
        assert services.next_stack_id(c, "G1_rubber_ring") == "G1-001"
        services.save_capture(c, data=_jpg(), filename="a.png", category="G1_rubber_ring",
                              true_count=4, stack_id="G1-001", session_id="s")
        assert services.next_stack_id(c, "G1_rubber_ring") == "G1-002"
        services.upsert_spec(c, "G9_test", "d", "steel", 50, 30, 2, None)
        try:
            services.upsert_spec(c, "G9_test", "d", "steel", 30, 50, 2, None); assert False
        except services.ValidationError:
            pass
        d = services.dataset_summary(c)
        assert d["totals"] == {"stacks": 1, "images": 1} and d["warnings"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
