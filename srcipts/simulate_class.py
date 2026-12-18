"""Make a simulated class: 300 ERD submissions to one question, 100 graded by a TA and 200 not yet.

The TA's grade is the rubric score plus a little human noise. In the 200 later-graded submissions we
plant a few grading slips (the TA keyed in a grade that is off by 3-6 points) so we can check whether
the tool's alert catches them.
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erdgrader.draw import render  # noqa: E402
from erdgrader.grading import rubric_score, student_submission  # noqa: E402
from erdgrader.schema import ground_truth_text  # noqa: E402

N, N_GRADED, SLIP_RATE = 300, 100, 0.06

if __name__ == "__main__":
    rng = random.Random(2024)        # drawings
    grader = random.Random(7)        # TA noise and slips, kept separate so they never change the drawings
    out = ROOT / "data" / "class"
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    i = 0
    while i < N:
        erd = student_submission(rng)
        try:
            img, _ = render(erd, rng.randrange(10**9))
        except (ValueError, StopIteration):
            continue
        sid = f"s{i:03d}"
        img.save(out / "images" / f"{sid}.jpg", quality=90)
        true = rubric_score(erd)
        ta = min(20, max(0, round((true + grader.gauss(0, 0.35)) * 4) / 4))
        graded = i < N_GRADED
        slip = (not graded) and grader.random() < SLIP_RATE
        if slip:
            # a real slip moves the grade 3-6 points; near 20 it can only go down, near 0 only up
            size = grader.uniform(3, 6)
            up = ta + size <= 20 and (ta - size < 0 or grader.random() < 0.5)
            ta = round((ta + size if up else ta - size) * 4) / 4
        rows.append({"sid": sid, "split": "graded" if graded else "ungraded", "rubric_score": true,
                     "ta_grade": ta, "planted_slip": int(slip), "truth_text": repr(ground_truth_text(erd))})
        i += 1
    with open(out / "submissions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} submissions, {sum(r['planted_slip'] for r in rows)} planted slips")
