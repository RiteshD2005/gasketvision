"""Phone-as-camera over USB.

Two ways to use the phone, both driven from the laptop (the browser only shows what the server sends):

1. mode="ipwebcam"  (RECOMMENDED, Android)
   Android app "IP Webcam" runs a tiny web server on the phone. Over USB we forward the phone's port to the
   laptop with  `adb forward tcp:8080 tcp:8080`, so the phone appears at http://127.0.0.1:8080 with no Wi-Fi.
   Big advantage: /photoaf.jpg returns a FULL-RESOLUTION still photo taken after autofocus (e.g. 4000x3000),
   not a compressed video frame. Thin gasket seams need that resolution.

2. mode="device"  (Android or iPhone)
   Apps like DroidCam / Iriun / Camo turn the phone into a normal USB webcam on the laptop. We read it with
   OpenCV like any webcam. Simpler, but you only get video-frame resolution (usually 1280x720 or 1920x1080).

3. mode="demo"  - renders SYNTHETIC stacks so you can try the app before the phone is set up.
   Never collect real data in this mode (the UI shows a warning).
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from . import config

MODES = ("ipwebcam", "device", "demo")
DEFAULTS = {
    "mode": "ipwebcam",
    "url": "http://127.0.0.1:8080",   # after `adb forward`, the phone lives here
    "photo_path": "auto",             # auto = try /photoaf.jpg, then /photo.jpg, then /shot.jpg
    "device_index": 1,                # 0 is usually the laptop's own webcam; the phone app is often 1 or 2
    "width": 1920,
    "height": 1080,
}
PREVIEW_MAX_W = 960


class CameraError(RuntimeError):
    """Human-readable problem with the camera (shown in the UI)."""


# ------------------------------------------------------------------ settings
def _settings_path() -> Path:
    return config.DATA_DIR / "camera.json"


def load_settings() -> dict:
    p = _settings_path()
    s = dict(DEFAULTS)
    if p.is_file():
        try:
            s.update(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    return s


def save_settings(new: dict) -> dict:
    s = load_settings()
    s.update({k: v for k, v in (new or {}).items() if k in DEFAULTS})
    if s["mode"] not in MODES:
        raise CameraError(f"mode must be one of {MODES}")
    s["url"] = str(s["url"]).strip().rstrip("/")
    if not s["url"].startswith(("http://", "https://")):
        s["url"] = "http://" + s["url"]
    s["device_index"] = int(s["device_index"])
    s["width"], s["height"] = int(s["width"]), int(s["height"])
    if not (0 <= s["device_index"] <= 20):
        raise CameraError("device_index must be 0-20")
    config.ensure_dirs()
    _settings_path().write_text(json.dumps(s, indent=2))
    reset()
    return s


# ------------------------------------------------------------------ adb (USB port forwarding)
def find_adb() -> Optional[str]:
    """adb from PATH, ANDROID_HOME, or a platform-tools folder unzipped into the project's tools/ dir."""
    exe = "adb.exe" if sys.platform.startswith("win") else "adb"
    cands = [shutil.which("adb")]
    for env in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(env):
            cands.append(str(Path(os.environ[env]) / "platform-tools" / exe))
    cands.append(str(config.ROOT / "tools" / "platform-tools" / exe))
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def _adb(adb: str, *args, timeout=15) -> Tuple[int, str]:
    try:
        p = subprocess.run([adb, *args], capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def adb_forward(port: int = 8080) -> dict:
    """Forward phone:port -> laptop:port over USB. Returns {ok, message, devices}."""
    adb = find_adb()
    if not adb:
        return {"ok": False, "devices": [], "message":
                "adb not found. Download 'SDK Platform-Tools' from developer.android.com, unzip it into "
                "the project's tools/ folder (so tools/platform-tools/adb exists), and try again."}
    _, out = _adb(adb, "devices")
    devs = [ln.split("\t") for ln in out.splitlines()[1:] if "\t" in ln]
    ready = [d[0] for d in devs if d[1] == "device"]
    if any(d[1] == "unauthorized" for d in devs):
        return {"ok": False, "devices": devs, "message":
                "Phone found but not authorised: unlock the phone and tap 'Allow USB debugging', then retry."}
    if not ready:
        return {"ok": False, "devices": devs, "message":
                "No phone visible to adb. Check: USB cable supports data, USB debugging is ON "
                "(Settings > Developer options), USB mode is 'File transfer'."}
    if len(ready) > 1:
        return {"ok": False, "devices": devs, "message": f"{len(ready)} devices connected - unplug all but one."}
    code, out = _adb(adb, "-s", ready[0], "forward", f"tcp:{port}", f"tcp:{port}")
    if code != 0:
        return {"ok": False, "devices": devs, "message": f"adb forward failed: {out}"}
    return {"ok": True, "devices": devs, "message": f"USB link ready: phone port {port} -> laptop port {port}."}


# ------------------------------------------------------------------ camera backends
def _encode(img: np.ndarray, quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise CameraError("Could not encode JPEG.")
    return buf.tobytes()


def _shrink(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= PREVIEW_MAX_W:
        return img
    return cv2.resize(img, (PREVIEW_MAX_W, int(h * PREVIEW_MAX_W / w)), interpolation=cv2.INTER_AREA)


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise CameraError("Camera returned data that is not an image.")
    return img


class IPWebcam:
    PHOTO_PATHS = ("/photoaf.jpg", "/photo.jpg", "/shot.jpg")

    def __init__(self, url: str, photo_path: str = "auto"):
        self.url = url.rstrip("/")
        self.photo_path = photo_path
        self._working_path: Optional[str] = None
        self._tried_forward = False

    def _get(self, path: str, timeout: float) -> bytes:
        try:
            with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, OSError) as e:
            # cable re-plugged? the adb forward is lost -> re-create it once automatically
            if not self._tried_forward and ("127.0.0.1" in self.url or "localhost" in self.url):
                self._tried_forward = True
                port = int(self.url.rsplit(":", 1)[-1]) if self.url.rsplit(":", 1)[-1].isdigit() else 8080
                if adb_forward(port)["ok"]:
                    return self._get(path, timeout)
            raise CameraError(
                f"Cannot reach the phone at {self.url} ({getattr(e, 'reason', e)}). Is IP Webcam showing "
                f"'Start server' running, and did you press 'Save & connect phone over USB' in the Camera tab?")

    def preview_jpeg(self) -> bytes:
        return _encode(_shrink(_decode(self._get("/shot.jpg", 4))), 80)

    def snapshot(self) -> bytes:
        paths = [self.photo_path] if self.photo_path not in ("", "auto") else (
            [self._working_path] if self._working_path else list(self.PHOTO_PATHS))
        last = None
        for p in paths:
            try:
                data = self._get(p, 20)          # full-res + autofocus can take a few seconds
                _decode(data)                    # validate; keep the phone's original JPEG bytes
                self._working_path = p
                return data
            except urllib.error.HTTPError as e:
                last = e
        raise CameraError(f"Phone app did not return a photo ({last}). Try photo_path=/shot.jpg in Camera settings.")

    def close(self):
        pass


class DeviceCam:
    def __init__(self, index: int, width: int, height: int):
        self.index, self.width, self.height = index, width, height
        self.cap = None
        self.lock = threading.Lock()

    def _open(self):
        if self.cap is not None and self.cap.isOpened():
            return
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            raise CameraError(f"No camera at device index {self.index}. Press 'Find devices' in the Camera tab. "
                              "Is the DroidCam/Iriun desktop client running and connected?")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap = cap

    def _frame(self, flush: int = 0) -> np.ndarray:
        with self.lock:
            self._open()
            for _ in range(flush):              # drop buffered (old) frames so the photo is "now"
                self.cap.grab()
            ok, img = self.cap.read()
        if not ok or img is None:
            self.close()
            raise CameraError("Camera opened but returned no frame (is another app using it?).")
        return img

    def preview_jpeg(self) -> bytes:
        return _encode(_shrink(self._frame()), 80)

    def snapshot(self) -> bytes:
        return _encode(self._frame(flush=4), 95)

    def close(self):
        with self.lock:
            if self.cap is not None:
                self.cap.release()
            self.cap = None


class DemoCam:
    """Synthetic stacks for trying the UI. Never for real data."""

    def __init__(self):
        from . import db, synth
        self._synth = synth
        with db.session() as c:
            self.specs = [dict(r) for r in c.execute("SELECT * FROM specs")]
        self.rng = np.random.default_rng()
        self._img = None
        self._t = 0.0

    def _current(self) -> np.ndarray:
        if self._img is None or time.time() - self._t > 4:   # new fake stack every 4 s
            spec = self.specs[int(self.rng.integers(len(self.specs)))]
            self._img = self._synth.render_stack(spec, int(self.rng.integers(2, 21)), self.rng, size=(1600, 1200))
            self._t = time.time()
        return self._img

    def preview_jpeg(self) -> bytes:
        return _encode(_shrink(self._current()), 80)

    def snapshot(self) -> bytes:
        return _encode(self._current(), 95)

    def close(self):
        pass


# ------------------------------------------------------------------ singleton used by the API
_cam = None
_cam_lock = threading.Lock()


def get_camera():
    global _cam
    with _cam_lock:
        if _cam is None:
            s = load_settings()
            if s["mode"] == "ipwebcam":
                _cam = IPWebcam(s["url"], s["photo_path"])
            elif s["mode"] == "device":
                _cam = DeviceCam(s["device_index"], s["width"], s["height"])
            else:
                _cam = DemoCam()
        return _cam


def reset() -> None:
    global _cam
    with _cam_lock:
        if _cam is not None:
            _cam.close()
        _cam = None


def connect() -> dict:
    """Set up the link (adb forward when needed) and take one test photo."""
    s = load_settings()
    msgs = []
    if s["mode"] == "ipwebcam" and ("127.0.0.1" in s["url"] or "localhost" in s["url"]):
        port = int(s["url"].rsplit(":", 1)[-1]) if s["url"].rsplit(":", 1)[-1].isdigit() else 8080
        fw = adb_forward(port)
        if not fw["ok"]:
            msgs.append(fw["message"])     # maybe already forwarded / reachable: still try the photo below
        else:
            msgs.append(fw["message"])
    reset()
    t0 = time.time()
    try:
        img = _decode(get_camera().snapshot())
    except CameraError as e:
        return {"ok": False, "message": " ".join(msgs + [str(e)])}
    h, w = img.shape[:2]
    msgs.append(f"Test photo OK: {w}x{h} px in {time.time() - t0:.1f} s.")
    if w * h < 1280 * 720:
        msgs.append("Resolution is low - raise it in the phone app (Photo resolution) or Camera settings.")
    return {"ok": True, "message": " ".join(msgs), "width": w, "height": h, "mode": s["mode"]}


def list_devices(max_index: int = 6) -> list:
    """Probe webcam indices (for mode='device'). Releases the current camera first."""
    reset()
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, img = cap.read()
            if ok and img is not None:
                found.append({"index": i, "width": img.shape[1], "height": img.shape[0]})
        cap.release()
    return found
