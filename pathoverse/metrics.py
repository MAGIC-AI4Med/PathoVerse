"""Task metrics computed from saved predictions, without loading a model."""

from collections import defaultdict

import numpy as np
from lifelines.utils import concordance_index
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, roc_auc_score

from .questions import choice, choices


def finite_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if np.isfinite(value) else None


def reference(row, task):
    """Return a usable task reference, or None for an unlabeled record."""
    if task == "mcqa":
        label = choice(row["conversations"][1].get("value"))
        return label if label in choices(row) else None
    if task == "regression":
        target = row.get("regression_targets")
        if isinstance(target, list):
            target = target[0] if target else None
        return finite_number(target)
    if task == "survival":
        target = row.get("survival_targets")
        if not isinstance(target, dict):
            return None
        time = finite_number(target.get("time"))
        event = finite_number(target.get("event"))
        return (
            (time, event)
            if time is not None and time >= 0 and event in (0, 1)
            else None
        )
    raise ValueError(f"Unsupported task: {task}")


def labeled_rows(rows, task):
    return [(r, t) for r in rows if (t := reference(r, task)) is not None]


def mcqa(rows):
    labeled = labeled_rows(rows, "mcqa")
    result = {"count": len(rows), "labeled_count": len(labeled)}
    if not labeled:
        return result
    rows, targets = zip(*labeled)
    options = [choices(r) for r in rows]
    predictions = [choice(r.get("prediction_text")) for r in rows]
    predictions = [p if p in o else "" for p, o in zip(predictions, options)]
    result.update(
        accuracy=float(np.mean(np.array(targets) == np.array(predictions))),
        invalid_predictions=sum(not p for p in predictions),
    )
    binary = all(len(o) == 2 for o in options)
    global_labels = len({frozenset(o.values()) for o in options}) == 1
    if binary or global_labels:
        # Binary metrics use letters; shared multiclass metrics use option content.
        if binary:
            y, p = targets, predictions
        else:
            y = [o[t] for o, t in zip(options, targets)]
            p = [o.get(t, "") for o, t in zip(options, predictions)]
        result["weighted_f1"] = float(
            f1_score(y, p, average="weighted", zero_division=0)
        )
        y, p = np.asarray(y), np.asarray(p)
        result["balanced_accuracy"] = float(
            np.mean([(p[y == label] == label).mean() for label in np.unique(y)])
        )
    if binary and len(set(targets)) == 2:
        labels = sorted(set(targets))
        positive = "A" if "A" in labels else labels[0]
        negative = next(x for x in labels if x != positive)
        scored = []
        for t, r, o in zip(targets, rows, options):
            logits = r.get("mcqa_choice_logits") or {}
            if not all(k in o for k in (positive, negative)):
                continue
            pos = finite_number(logits.get(positive))
            neg = finite_number(logits.get(negative))
            if pos is not None and neg is not None:
                scored.append((t == positive, pos - neg))
        if len({t for t, _ in scored}) == 2:
            result["auroc"] = float(
                roc_auc_score([x[0] for x in scored], [x[1] for x in scored])
            )
    return result


def regression(rows):
    labeled = labeled_rows(rows, "regression")
    pairs = [(finite_number(r.get("regression_prediction")), t) for r, t in labeled]
    values = np.asarray([(p, t) for p, t in pairs if p is not None], dtype=float)
    result = {
        "count": len(rows),
        "labeled_count": len(labeled),
        "valid_count": len(values),
    }
    if not len(values):
        return result
    pred, target = values.T
    error = pred - target
    total = ((target - target.mean()) ** 2).sum()
    result.update(
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(abs(error))),
        r2=float(1 - (error**2).sum() / total) if total else 0.0,
    )
    if len(values) > 1 and np.ptp(pred) and np.ptp(target):
        result.update(
            pearson=float(pearsonr(pred, target).statistic),
            spearman=float(spearmanr(pred, target).statistic),
        )
    return result


def survival(rows):
    labeled = labeled_rows(rows, "survival")
    values = []
    for r, (time, event) in labeled:
        prediction = r.get("survival_prediction") or {}
        risk = finite_number(prediction.get("risk_score"))
        if risk is not None:
            values.append((time, -risk, event))
    result = {
        "count": len(rows),
        "labeled_count": len(labeled),
        "valid_count": len(values),
    }
    if not labeled:
        return result
    try:
        result["c_index"] = float(concordance_index(*zip(*values))) if values else None
        if not values:
            result["reason"] = "No valid survival predictions"
    except ZeroDivisionError:
        result["c_index"] = None
        result["reason"] = "No admissible survival pairs"
    return result


def survival_overall(summaries):
    """Sample-weighted mean of evaluable within-project C-indices."""
    counts = {
        key: sum(s[key] for s in summaries)
        for key in ("count", "labeled_count", "valid_count")
    }
    evaluable = [s for s in summaries if s.get("c_index") is not None]
    n = sum(s["valid_count"] for s in evaluable)
    counts["evaluable_count"] = n
    counts["evaluable_projects"] = len(evaluable)
    counts["c_index"] = (
        sum(s["c_index"] * s["valid_count"] for s in evaluable) / n if n else None
    )
    if not n:
        counts["reason"] = "No evaluable survival projects"
    return counts


def evaluate(rows):
    groups = defaultdict(list)
    for row in rows:
        task = row["category"].split("::")[0]
        key = (
            f"{row['category']}/{row.get('project', 'unknown')}"
            if task == "survival"
            else row["category"]
        )
        groups[key].append(row)
    result = {
        key: {"mcqa": mcqa, "regression": regression, "survival": survival}[
            key.split("::")[0]
        ](group)
        for key, group in sorted(groups.items())
    }
    if not any(v["labeled_count"] for v in result.values()):
        return {}
    overall_metrics = {}
    for task, fn in [("mcqa", mcqa), ("regression", regression)]:
        group = [r for r in rows if r["category"].startswith(task + "::")]
        if group:
            if task == "regression":
                overall_metrics["regression/overall"] = fn(group)
            else:
                summaries = [v for k, v in result.items() if k.startswith("mcqa::")]
                overall = {
                    "count": len(group),
                    "labeled_count": sum(s["labeled_count"] for s in summaries),
                    "invalid_predictions": sum(
                        s.get("invalid_predictions", 0) for s in summaries
                    ),
                }
                for metric in ("accuracy", "weighted_f1", "balanced_accuracy", "auroc"):
                    parts = [
                        (s[metric], s["labeled_count"])
                        for s in summaries
                        if metric in s
                    ]
                    if parts:
                        overall[metric] = sum(v * n for v, n in parts) / sum(
                            n for _, n in parts
                        )
                overall_metrics["mcqa/overall"] = overall
    endpoints = defaultdict(list)
    for key, summary in result.items():
        if key.startswith("survival::"):
            endpoints[key.split("/", 1)[0]].append(summary)
    for endpoint, summaries in sorted(endpoints.items()):
        overall_metrics[f"{endpoint}/overall"] = survival_overall(summaries)
    return {**overall_metrics, **result}
