"""Figures for the README and case study, all drawn from files in outputs/."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
FIG = ROOT / "docs" / "img"
FIG.mkdir(parents=True, exist_ok=True)

INK, BLUE, GOLD, RED, GREY = "#1c2541", "#2e5eaa", "#d9a21b", "#c4452f", "#8b93a7"
COLORS = {"entity": "#2e5eaa", "weak_entity": "#7a3fb0", "relationship": "#d9a21b", "ident_relationship": "#c4452f", "rel_attr": "#2f8f6b"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c9ccd6", "axes.labelcolor": INK,
                     "xtick.color": "#5b6378", "ytick.color": "#5b6378", "axes.spines.top": False, "axes.spines.right": False})


def annotate(img_path, result_json, out_path, max_w=1100):
    data = json.loads(Path(result_json).read_text())
    objs = data["objects"] if isinstance(data, dict) else None
    texts = data["text"] if isinstance(data, dict) else data
    img = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(str(ROOT / "assets/fonts/DejaVuSans.ttf"), 14)
    for o, t in zip(objs, texts):
        c = COLORS[o["type"]]
        x0, y0, x1, y1 = o["box"]
        d.rectangle([x0, y0, x1, y1], outline=c, width=3)
        label = f'{o["type"].replace("_", " ")} {o["conf"]:.2f}'
        tw = d.textlength(label, font=f)
        d.rectangle([x0, y0 - 18, x0 + tw + 8, y0], fill=c)
        d.text((x0 + 4, y0 - 17), label, font=f, fill="white")
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)), Image.LANCZOS)
    img.save(out_path, quality=88)


def stage2_scatter():
    df = pd.read_csv(ROOT / "outputs/stage2_predictions.csv")
    s = json.loads((ROOT / "outputs/stage2_summary.json").read_text())["tool"]
    th = s["threshold_points"]
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=160)
    ax.fill_between([0, 20], [0 - th, 20 - th], [0 + th, 20 + th], color="#e6effa", zorder=0, label=f"within {th} points: no alert")
    ax.plot([0, 20], [0, 20], color=GREY, lw=1, ls="--", zorder=1)
    clean, slip = df[df.planted_slip == 0], df[df.planted_slip == 1]
    flagged_clean = clean[clean.alert == 1]
    ax.scatter(clean.predicted, clean.ta_grade, s=26, color=BLUE, alpha=.55, edgecolor="white", lw=.6, label="TA grade, no slip", zorder=2)
    ax.scatter(flagged_clean.predicted, flagged_clean.ta_grade, s=34, facecolor="none", edgecolor=GOLD, lw=1.6, label="alert on a correct grade", zorder=3)
    ax.scatter(slip.predicted, slip.ta_grade, s=70, marker="X", color=RED, edgecolor="white", lw=.8, label="planted grading slip", zorder=4)
    ax.set_xlim(0, 20.5); ax.set_ylim(0, 20.5)
    ax.set_xlabel("Tool's predicted grade (out of 20)"); ax.set_ylabel("TA's grade (out of 20)")
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "stage2_scatter.png"); plt.close(fig)


if __name__ == "__main__":
    s1 = ROOT / "outputs/stage1"
    if s1.exists():
        annotate(ROOT / "data/synthetic/images/test/test_0025.jpg", s1 / "test_0025.json", FIG / "detect_test.jpg")
    s1s = ROOT / "outputs/stage1_stress"
    if s1s.exists():
        annotate(ROOT / "data/stress/images/stress_0003.jpg", s1s / "stress_0003.json", FIG / "detect_stress.jpg")
    if (ROOT / "outputs/stage2_predictions.csv").exists():
        stage2_scatter()
    for name in ["results.png", "confusion_matrix_normalized.png"]:
        p = ROOT / "runs/erd" / name
        if p.exists():
            Image.open(p).save(FIG / f"yolo_{name}")
    print("figures in docs/img")
