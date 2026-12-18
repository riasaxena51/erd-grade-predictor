"""Generate the training data: 600 train, 100 validation and 60 test ERDs with exact labels."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erdgrader.generate import build_dataset  # noqa: E402

if __name__ == "__main__":
    build_dataset(ROOT / "data/synthetic", 600, 100, 60, seed=0)
    print("wrote data/synthetic (images, YOLO labels, ground-truth text)")
