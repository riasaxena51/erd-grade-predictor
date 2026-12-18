# ERD Grade Predictor

Reads a student's Entity Relationship Diagram from an image, finds every shape with a YOLOv8 detector, reads the text with OCR, and predicts the grade from submissions a TA has already graded. If the TA's grade and the prediction disagree by more than 2.5 points out of 20, the tool asks the TA to double-check.

**Case study:** https://riasaxena51.github.io/projects/erd-grader/

> **Independent rebuild, December 2026,** of my Purdue CS 473 team project (fall 2024). On the original five-person team, I set up and ran the YOLO training and wrote the OCR module. That version was trained on real students' ERDs, which can't be shared, so this rebuild generates its own diagrams. None of the original code or data is used here.

![Detector output on a test ERD](docs/img/detect_test.jpg)

## Results

| | Test set (60 ERDs, training styles) | Stress set (60 ERDs, unseen fonts, tilt, noise, low resolution) |
|---|---|---|
| Object detection F1 | **1.00** | **0.995** |
| OCR F1 | **0.97** | 0.60 |
| Overall Stage 1 F1 | **0.99** | 0.75 |

The F1 scores use the course's own definitions: bag-of-words precision and recall, duplicates kept.

**Grade prediction (simulated class of 300: 100 graded, 200 to predict, rubric out of 20), run on what the detector and OCR actually read:**

| Method | Average miss vs the TA's grade |
|---|---|
| Predict the class average | 2.28 points |
| Copy the most similar graded ERD (the brief's kNN idea) | 1.02 points |
| **Learn what each diagram part is worth (ridge regression)** | **0.42 points** |

- 92% of predictions land within 1 point of the TA's grade.
- **All 16** planted grading slips (grades keyed in 3–6 points off) were flagged.
- **2 of 184** correct grades were flagged.

The method is chosen by 5-fold cross-validation on the 100 graded ERDs only; the 200 ungraded ones are never used to choose.

## What the results do and don't show

- **Detection holds up and OCR is the weak point.** On tilted, blurry scans in fonts the model never saw, detection stayed at 0.995 F1 while OCR fell to 0.60. It misreads words like "name" as "ndme" or "PK" as "px". A handwriting-specific text model would be the next step.
- **The diagrams are generated, not real student work.** The test set uses the training styles, so its near-perfect scores are the easy case. The stress set is the more honest estimate of real-world accuracy.
- **The class is simulated.** Students' mistakes and the TA's grading noise are modeled, so the grade-prediction numbers show the method works rather than promising a result on a real course.
- **One question, one rubric.** A new assignment needs its own reference solution and graded examples.

## How it works

1. **Generate training data** (`src/erdgrader/draw.py`, `generate.py`). The generator draws ERDs with entities, weak entities (double boxes), relationships (diamonds), identifying relationships (double diamonds) and relationship attributes (ovals). Styles vary on purpose: 9 fonts (4 printed, 5 handwritten), wobbly hand-drawn lines, paper tint, blur and JPEG artifacts. Because the code places every shape, the labels are exact and nothing is labeled by hand. The original team hand-labeled 140 images in CVAT.
2. **Module 1, object detection** (`pipeline.detect_objects`). YOLOv8n, fine-tuned for 25 epochs on 600 generated ERDs. It takes an image path and returns each object's type, box and confidence.
3. **Module 2, OCR** (`pipeline.read_text`). EasyOCR reads each box. Diamonds and ovals are cropped to their middle so the corners and lines aren't read as text. Output is the course format: `[["entity", "airline", "PK", "code", "name"], ["relationship", "operates"], ...]`. An optional word list (the TA's reference solution) snaps near-misses like "passanger" back to "passenger".
4. **Stage 2, grade prediction** (`grading.py`). Each submission becomes a set of tokens, such as `E:ticket` (entity), `W:ticket` (weak entity), `A:flight.number` (attribute) and `R:books` (relationship). Two predictors learn from the graded set: kNN on Jaccard similarity and ridge regression on the tokens. The learned weights read like a rubric: the three relationships and the key entities carry the most points.

## Run it

```bash
pip install -r requirements.txt
python scripts/read_erd.py examples/erd_example.jpg   # Modules 1 and 2 on one image (uses models/erd_yolov8n.pt)

# full pipeline, from scratch (CPU is fine; training took about 90 minutes)
python scripts/make_data.py          # 600 train / 100 val / 60 test ERDs with labels
python scripts/train.py              # fine-tune YOLOv8n -> models/erd_yolov8n.pt
python scripts/run_stage1.py         # detection + OCR F1 on the test set
python scripts/run_stage1.py stress  # same on the stress set
python scripts/simulate_class.py     # 300 submissions, TA grades, planted slips
python scripts/run_stage2.py         # grade prediction + alerts
python scripts/make_figures.py
pytest -q tests
```

Every number above comes from `outputs/stage1_summary.json`, `outputs/stage1_stress_summary.json` and `outputs/stage2_summary.json`.

## Repository layout

```
src/erdgrader/   schema, drawing, dataset generation, stress set, pipeline (Modules 1-2), metrics, grading (Stage 2)
scripts/         make_data, train, run_stage1, simulate_class, run_stage2, make_figures, read_erd
models/          erd_yolov8n.pt (trained detector, 6 MB)
outputs/         per-image results and summaries
data/class/      submissions.csv (rubric score, TA grade, planted slips); images regenerate from the script
docs/img/        figures
tests/           unit tests (run on every push)
```

Fonts are open-licence and listed in `assets/fonts/FONTS.md`. Code is MIT licensed.
