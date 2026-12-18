import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from erdgrader.draw import render
from erdgrader.generate import random_erd
from erdgrader.grading import choose_k, jaccard, predict, reference, rubric_score, student_submission, tokens
from erdgrader.metrics import prf, stage1
from erdgrader.schema import ground_truth_text


def test_prf_keeps_duplicates():
    # two entities found, three expected: bag semantics, not set semantics
    p, r, f = prf(["entity", "entity", "relationship"], ["entity", "entity", "entity", "relationship"])
    assert p == 1.0 and r == 0.75 and round(f, 4) == round(2 * 0.75 / 1.75, 4)


def test_stage1_perfect_and_empty():
    truth = [["entity", "airline", "PK", "code"], ["relationship", "operates"]]
    assert stage1(truth, truth)["overall_f1"] == 1.0
    assert stage1([], truth)["overall_f1"] == 0.0


def test_reference_scores_full_marks():
    assert rubric_score(reference()) == 20


def test_students_never_beat_reference():
    rng = random.Random(1)
    for _ in range(200):
        assert 0 <= rubric_score(student_submission(rng)) <= 20


def test_labels_inside_image():
    rng = random.Random(7)
    for _ in range(20):
        try:
            img, boxes = render(random_erd(rng), rng.randrange(10**9))
        except ValueError:
            continue
        W, H = img.size
        for b in boxes:
            assert 0 <= b.x0 < b.x1 <= W and 0 <= b.y0 < b.y1 <= H


def test_tokens_and_knn():
    ref = tokens(ground_truth_text(reference()))
    assert "W:ticket" in ref and "I:holds" in ref and "A:airline.code" in ref
    graded = {"a": (ref, 20.0), "b": ({"E:airline"}, 4.0)}
    pred = predict({"x": set(ref)}, graded, k=1)["x"]
    assert pred.predicted == 20.0 and jaccard(ref, ref) == 1.0
    k, _ = choose_k(graded, candidates=(1,))
    assert k == 1


def test_regression_learns_rubric_weights():
    from erdgrader.grading import TokenRegression
    rng = random.Random(3)
    graded = {}
    for i in range(80):
        e = student_submission(rng)
        graded[f"g{i}"] = (tokens(ground_truth_text(e)), rubric_score(e))
    reg = TokenRegression().fit(graded)
    full = reg.predict({"ref": tokens(ground_truth_text(reference()))})["ref"]
    assert full > 18          # a perfect answer should be predicted near full marks
