"""Run Modules 1 and 2 on one ERD image and print the result in the course format.

python scripts/read_erd.py path/to/erd.jpg
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erdgrader.pipeline import detect_objects, read_text  # noqa: E402

if __name__ == "__main__":
    img = sys.argv[1]
    objs = detect_objects(img)
    print("Module 1 (objects):")
    for o in objs:
        print(f"  {o['type']:<19} box={o['box']}  conf={o['conf']}")
    print("Module 2 (text):")
    print(json.dumps(read_text(img, objs)))
