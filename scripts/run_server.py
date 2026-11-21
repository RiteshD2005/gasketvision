"""Start the app.  python scripts/run_server.py   ->  http://127.0.0.1:8000
(Use --host 0.0.0.0 to open it from a phone on the same Wi-Fi; camera access from a phone browser
needs HTTPS, but the 'Upload / take photo' button works over plain HTTP.)"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import uvicorn

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
a = ap.parse_args()
uvicorn.run("gasketvision.app:app", host=a.host, port=a.port, reload=False)
