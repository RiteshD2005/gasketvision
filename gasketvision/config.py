"""Central configuration. Every tunable number lives here so experiments are reproducible."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REAL_DIR = DATA_DIR / "real"            # real captured images (reported results use ONLY these)
SYNTH_DIR = DATA_DIR / "synthetic"      # smoke-test images (never used for reported results)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DB_PATH = DATA_DIR / "gasketvision.db"

SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)       # paper: 70/15/15 by physical stack, not by image
CLASSIFIER_INPUT = 224                  # paper: MobileNetV2, 224x224


@dataclass(frozen=True)
class QualityThresholds:
    """Image-quality gate. Defaults are starting points; tune on your own phone/lighting."""
    min_width: int = 640
    min_height: int = 480
    min_sharpness: float = 60.0         # variance of Laplacian; lower = blurrier
    min_brightness: float = 50.0        # mean gray level 0-255
    max_brightness: float = 215.0
    min_contrast: float = 25.0          # std of gray levels
    max_clipped_frac: float = 0.10      # fraction of pixels at 0 or 255


QUALITY = QualityThresholds()


def ensure_dirs() -> None:
    for d in (DATA_DIR, REAL_DIR, SYNTH_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
