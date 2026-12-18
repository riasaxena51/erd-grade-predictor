"""Stage 1 evaluation: OD, OCR and overall F1 with the course's bag-of-words metrics.

python scripts/run_stage1.py            # held-out test set, same drawing styles as training
python scripts/run_stage1.py stress     # stress set: unseen fonts, tilt, noise, low resolution
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erdgrader.metrics import ocr_bags, od_bags, prf, stage1  # noqa: E402
from erdgrader.pipeline import analyze  # noqa: E402

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "test"
    img_dir = ROOT / ("data/stress/images" if which == "stress" else "data/synthetic/images/test")
    txt_dir = ROOT / ("data/stress/text" if which == "stress" else "data/synthetic/text/test")
    if which == "stress" and not img_dir.exists():
        from erdgrader.stress import build_stress
        build_stress(ROOT / "data/stress")
    test = sorted(img_dir.glob("*.jpg"))
    out_dir = ROOT / "outputs"
    tag = "" if which == "test" else "_stress"
    (out_dir / f"stage1{tag}").mkdir(parents=True, exist_ok=True)
    rows, allp, allt = [], [], []
    for p in test:
        objs, text = analyze(p)
        truth = json.loads((txt_dir / f"{p.stem}.json").read_text())
        (out_dir / f"stage1{tag}" / f"{p.stem}.json").write_text(json.dumps({"objects": objs, "text": text}))
        m = stage1(text, truth)
        rows.append({"image": p.name, "objects_true": len(truth), "objects_found": len(objs), **{k: round(v, 4) for k, v in m.items()}})
        allp += text
        allt += truth
        print(p.name, round(m["overall_f1"], 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"stage1{tag}_per_image.csv", index=False)
    # pooled over all test images (one big bag), alongside the per-image average
    op = prf(od_bags(allp), od_bags(allt))
    tp = prf(ocr_bags(allp), ocr_bags(allt))
    summary = {
        "images": len(df),
        "mean_per_image": {k: round(df[k].mean(), 4) for k in ["od_p", "od_r", "od_f1", "ocr_p", "ocr_r", "ocr_f1", "overall_f1"]},
        "pooled": {"od_p": round(op[0], 4), "od_r": round(op[1], 4), "od_f1": round(op[2], 4),
                   "ocr_p": round(tp[0], 4), "ocr_r": round(tp[1], 4), "ocr_f1": round(tp[2], 4),
                   "overall_f1": round(2 * op[2] * tp[2] / (op[2] + tp[2]), 4)},
        "perfect_images": int((df.overall_f1 >= 0.9999).sum()),
    }
    (out_dir / f"stage1{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
