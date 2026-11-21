"""Test helper: run code against a throw-away project folder and restore the real config afterwards."""
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gasketvision import config, db  # noqa: E402

_KEYS = ("ROOT", "DATA_DIR", "REAL_DIR", "SYNTH_DIR", "MODELS_DIR", "REPORTS_DIR", "DB_PATH")


@contextmanager
def temp_project():
    """Yields an open connection to a fresh database inside a temp folder."""
    saved = {k: getattr(config, k) for k in _KEYS}
    tmp = Path(tempfile.mkdtemp())
    config.ROOT = tmp
    config.DATA_DIR = tmp / "data"
    config.REAL_DIR = tmp / "data" / "real"
    config.SYNTH_DIR = tmp / "data" / "synthetic"
    config.MODELS_DIR = tmp / "models"
    config.REPORTS_DIR = tmp / "reports"
    config.DB_PATH = tmp / "data" / "gasketvision.db"
    conn = None
    try:
        db.init_db()                      # seeds the real catalogue (catalogue/gaskets.csv)
        conn = db.connect()
        from gasketvision import services  # legacy test type used by the older tests
        services.upsert_spec(conn, "G1_rubber_ring", "Rubber flat ring", "NBR rubber", 60, 40, 3, 10)
        conn.commit()
        yield conn
    finally:
        if conn is not None:
            conn.close()
        for k, v in saved.items():
            setattr(config, k, v)
