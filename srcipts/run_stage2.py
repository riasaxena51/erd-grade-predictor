"""Stage 2: predict the 200 ungraded submissions from the 100 graded ones, then check the TA alert.

Outputs: outputs/stage2_predictions.csv and outputs/stage2_summary.json.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from erdgrader.grading import TokenRegression, choose_k, cv_mae, predict, reference, tokens  # noqa: E402
from erdgrader.pipeline import analyze  # noqa: E402
from erdgrader.schema import ground_truth_text  # noqa: E402

THRESHOLD = 2.5   # points out of 20; a gap bigger than this asks the TA to double-check


def extract_all(df):
    cache = ROOT / "outputs" / "stage2_extracted"
    cache.mkdir(parents=True, exist_ok=True)
    # the TA knows the words in their own reference solution, so OCR near-misses snap to them
    vocab = sorted({w for o in ground_truth_text(reference()) for w in o[1:] if w != "PK"})
    out = {}
    for sid in df.sid:
        f = cache / f"{sid}.json"
        if not f.exists():
            _, text = analyze(ROOT / "data/class/images" / f"{sid}.jpg", vocab=vocab)
            f.write_text(json.dumps(text))
            print(sid, flush=True)
        out[sid] = json.loads(f.read_text())
    return out


def evaluate(df, toks, label):
    g = df[df.split == "graded"]
    u = df[df.split == "ungraded"].copy()
    graded = {s: (toks[s], gr) for s, gr in zip(g.sid, g.ta_grade)}
    ung = {s: toks[s] for s in u.sid}
    # method 1, from the brief: copy the grades of the most similar graded ERDs
    k, loo = choose_k(graded)
    knn = predict(ung, graded, k)
    u["pred_knn"] = [knn[s].predicted for s in u.sid]
    u["nearest"] = [";".join(f"{n}:{sim:.2f}" for n, sim, _ in knn[s].neighbours) for s in u.sid]
    # method 2: learn what each part of the diagram is worth
    reg = TokenRegression().fit(graded)
    pr = reg.predict(ung)
    u["pred_reg"] = [pr[s] for s in u.sid]
    # pick the method with the lower cross-validated error on the graded set (never looks at the 200)
    cv = {"knn": cv_mae(graded, "knn", k), "regression": cv_mae(graded, "regression")}
    best = min(cv, key=cv.get)
    u["predicted"] = u["pred_knn"] if best == "knn" else u["pred_reg"]
    u["gap"] = (u.ta_grade - u.predicted).abs()
    u["alert"] = (u.gap > THRESHOLD).astype(int)
    clean = u[u.planted_slip == 0]
    slips = u[u.planted_slip == 1]

    def mae(col):
        return round(float((clean.ta_grade - clean[col]).abs().mean()), 3)

    res = {
        "inputs": label,
        "k_chosen_by_leave_one_out": k,
        "cv_mae_on_graded": cv,
        "method_used_for_alerts": best,
        "mae_knn": mae("pred_knn"),
        "mae_regression": mae("pred_reg"),
        "mae_baseline_mean_grade": round(float((clean.ta_grade - g.ta_grade.mean()).abs().mean()), 3),
        "within_1_point": round(float(((clean.ta_grade - clean.predicted).abs() <= 1).mean()), 3),
        "correlation": round(float(np.corrcoef(clean.ta_grade, clean.predicted)[0, 1]), 3),
        "planted_slips": int(len(slips)),
        "slips_flagged": int(slips.alert.sum()),
        "clean_flagged": int(clean.alert.sum()),
        "clean_total": int(len(clean)),
        "threshold_points": THRESHOLD,
        "biggest_weights": reg.top_weights(),
    }
    return u, res


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data/class/submissions.csv")
    extracted = extract_all(df)
    toks_tool = {s: tokens(extracted[s]) for s in df.sid}
    toks_true = {s: tokens(ast.literal_eval(t)) for s, t in zip(df.sid, df.truth_text)}
    u, res_tool = evaluate(df, toks_tool, "tool output (detector + OCR)")
    _, res_true = evaluate(df, toks_true, "perfect extraction (upper bound)")
    out = ROOT / "outputs"
    u.drop(columns=["truth_text"]).to_csv(out / "stage2_predictions.csv", index=False)
    summary = {"tool": res_tool, "perfect_extraction": res_true}
    (out / "stage2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
