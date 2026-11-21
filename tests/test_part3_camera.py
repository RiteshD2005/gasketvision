"""Run:  python tests/test_part3_camera.py
Tests the phone-camera code against a FAKE 'IP Webcam' server, plus frozen splits and ROI quality."""
import sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2, numpy as np
from gasketvision import camera, quality, splits


def _fake_phone():
    full = np.random.default_rng(0).integers(0, 255, (3000, 4000, 3), np.uint8)
    small = cv2.resize(full, (1280, 960))
    jpg = {"/photo.jpg": cv2.imencode(".jpg", full)[1].tobytes(),
           "/shot.jpg": cv2.imencode(".jpg", small)[1].tobytes()}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = jpg.get(self.path)
            if body is None:                       # pretend this phone app has no /photoaf.jpg
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_ipwebcam_fullres_with_fallback():
    srv = _fake_phone()
    try:
        cam = camera.IPWebcam(f"http://127.0.0.1:{srv.server_port}")
        img = cv2.imdecode(np.frombuffer(cam.snapshot(), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape[:2] == (3000, 4000)            # full-resolution still, not the video frame
        assert cam._working_path == "/photo.jpg"        # fell back from /photoaf.jpg
        prev = cv2.imdecode(np.frombuffer(cam.preview_jpeg(), np.uint8), cv2.IMREAD_COLOR)
        assert prev.shape[1] == camera.PREVIEW_MAX_W    # preview is downscaled for speed
    finally:
        srv.shutdown()


def test_unreachable_phone_gives_readable_error():
    cam = camera.IPWebcam("http://10.255.255.1:1")      # nothing there (and not localhost -> no adb)
    try:
        cam.preview_jpeg(); assert False
    except camera.CameraError as e:
        assert "Cannot reach the phone" in str(e)


def test_frozen_split_only_assigns_new_stacks():
    first = [{"stack_id": f"A-{i}", "session_id": "S1", "category": "A"} for i in range(20)]
    a1, _ = splits.split_stacks(first)
    more = first + [{"stack_id": f"A-{i}", "session_id": "S2", "category": "A"} for i in range(20, 40)]
    a2, _ = splits.split_stacks(more, existing=a1)
    assert all(a2[k] == v for k, v in a1.items())        # nobody moved
    n = {s: sum(v == s for v in a2.values()) for s in ("train", "val", "test")}
    assert n == {"train": 28, "val": 6, "test": 6}, n    # 70/15/15 of 40 after top-up


def test_quality_uses_roi():
    img = np.full((1200, 1600, 3), 250, np.uint8)        # bright white table (would fail: too bright)
    patch = np.repeat(np.random.default_rng(1).integers(10, 160, (400, 400, 1), np.uint8), 3, axis=2)
    img[400:800, 600:1000] = patch                       # textured dark stack in the middle
    assert not quality.assess(img)["ok"]
    assert quality.assess(img, roi=[600, 400, 400, 400])["ok"]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
