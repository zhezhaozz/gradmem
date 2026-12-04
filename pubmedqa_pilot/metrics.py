"""Classification metrics and paired bootstrap comparisons."""

import json
from pathlib import Path

import numpy as np

from pubmedqa_pilot.data import LABELS


def classification_metrics(gold, predicted):
    if not gold or len(gold) != len(predicted):
        raise ValueError("Require nonempty, equally sized labels/predictions")
    if any(x not in LABELS for x in list(gold) + list(predicted)):
        raise ValueError("Invalid label")
    matrix = np.zeros((3, 3), dtype=int)
    for actual, prediction in zip(gold, predicted):
        matrix[LABELS.index(actual), LABELS.index(prediction)] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = int(matrix[i, i])
        support, picks = int(matrix[i].sum()), int(matrix[:, i].sum())
        per_class[label] = {"precision": tp / picks if picks else 0.0,
                            "recall": tp / support if support else 0.0,
                            "f1": 2 * tp / (support + picks) if support + picks else 0.0,
                            "support": support}
    return {"n": len(gold), "accuracy": float(matrix.trace() / matrix.sum()),
            "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
            "per_class": per_class, "confusion_matrix": matrix.tolist(), "label_order": list(LABELS)}


def load_predictions(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or len({r["pmid"] for r in rows}) != len(rows):
        raise ValueError(f"Empty file or duplicate PMIDs: {path}")
    return {r["pmid"]: r for r in rows}


def compare_predictions(baseline, runs, resamples=10000, seed=42):
    if not runs or resamples < 100:
        raise ValueError("Require at least one GradMem run and at least 100 bootstrap resamples")
    ids = sorted(baseline)
    for run in runs:
        if set(run) != set(baseline):
            raise ValueError("Prediction files must contain exactly the same PMIDs")
        if any(run[i]["gold"] != baseline[i]["gold"] for i in ids):
            raise ValueError("Gold labels disagree across runs")
        for key in ("context_tokens", "evidence_sha256", "question_sha256"):
            if any(run[i].get(key) != baseline[i].get(key) for i in ids):
                raise ValueError(f"Paired inputs differ: {key}")
    gold = [baseline[i]["gold"] for i in ids]
    base_pred = [baseline[i]["prediction"] for i in ids]
    base_correct = np.array([a == b for a, b in zip(gold, base_pred)], dtype=float)
    deltas, details = [], []
    for run in runs:
        pred = [run[i]["prediction"] for i in ids]
        correct = np.array([a == b for a, b in zip(gold, pred)], dtype=float)
        deltas.append(correct - base_correct)
        details.append({"metrics": classification_metrics(gold, pred),
                        "accuracy_difference_pp": float((correct - base_correct).mean() * 100),
                        "agreement": float(np.mean(np.array(pred) == np.array(base_pred))),
                        "baseline_correct_memory_wrong": [i for i, b, m in zip(ids, base_correct, correct) if b and not m],
                        "baseline_wrong_memory_correct": [i for i, b, m in zip(ids, base_correct, correct) if not b and m]})
    # Average over seeds first, then bootstrap shared example IDs (never pool replicas).
    example_delta = np.mean(deltas, axis=0)
    rng = np.random.default_rng(seed)
    boot = np.array([example_delta[rng.integers(0, len(ids), len(ids))].mean() for _ in range(resamples)])
    accuracy = [d["metrics"]["accuracy"] for d in details]
    f1 = [d["metrics"]["macro_f1"] for d in details]
    return {"baseline": classification_metrics(gold, base_pred), "runs": details,
            "accuracy_mean": float(np.mean(accuracy)),
            "accuracy_sample_sd": float(np.std(accuracy, ddof=1)) if len(runs) > 1 else None,
            "macro_f1_mean": float(np.mean(f1)),
            "macro_f1_sample_sd": float(np.std(f1, ddof=1)) if len(runs) > 1 else None,
            "mean_accuracy_difference_pp": float(example_delta.mean() * 100),
            "paired_bootstrap_95ci_pp": (np.quantile(boot, [0.025, 0.975]) * 100).tolist(),
            "bootstrap_resamples": resamples, "bootstrap_seed": seed,
            "ci_scope": "Test-example uncertainty conditional on these trained checkpoints; seeds are paired by PMID"}
