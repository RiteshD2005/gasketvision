"""Check the phone camera from the command line (no browser needed).

    python scripts/phone_check.py                 # uses the settings saved in the Camera tab
    python scripts/phone_check.py --mode device --index 1
Saves reports/camera_test.jpg and prints the image-quality metrics of that photo."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2, numpy as np
from gasketvision import camera, config, quality

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=camera.MODES)
ap.add_argument("--url")
ap.add_argument("--index", type=int, dest="device_index")
a = ap.parse_args()
changes = {k: v for k, v in vars(a).items() if v is not None}
if changes:
    print("Saving camera settings:", camera.save_settings(changes))

s = camera.load_settings()
print("Camera mode:", s["mode"], "| url:", s["url"], "| device index:", s["device_index"])
if s["mode"] == "ipwebcam":
    print("adb:", camera.find_adb() or "NOT FOUND")
r = camera.connect()
print(("OK  " if r["ok"] else "FAIL") + " " + r["message"])
if not r["ok"]:
    sys.exit(1)
data = camera.get_camera().snapshot()
config.ensure_dirs()
out = config.REPORTS_DIR / "camera_test.jpg"
out.write_bytes(data)
img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
q = quality.assess(img)
print("Saved", out)
print("Quality:", "PASS" if q["ok"] else "FAIL " + "; ".join(q["reasons"]), q["metrics"])
camera.reset()
