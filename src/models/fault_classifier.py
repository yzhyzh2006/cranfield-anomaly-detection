"""Classify six Cranfield faults and evaluate diagnosis after detection."""

import csv
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

if __package__:
    from .experiment import (
        PROJECT_DIR, TEST_ROLES, build_parser, load_windows, safe_ratio, write_csv,
    )
    from .random_forest import fit_random_forest
else:
    from experiment import (
        PROJECT_DIR, TEST_ROLES, build_parser, load_windows, safe_ratio, write_csv,
    )
    from random_forest import fit_random_forest


FAULT_CLASSES = (1, 2, 3, 4, 5, 6)
DEFAULT_MIN_MARGIN = 0.15
WINDOW_FIELDS = (
    "fold", "run_id", "start_index", "end_index", "end_time_s", "fault_class",
    "candidate_1", "score_1", "candidate_2", "score_2", "margin",
)
EVENT_FIELDS = (
    "fold", "run_id", "event_number", "fault_class", "start_index", "end_index_exclusive",
    "alarm_index", "delay_s", "candidate_1", "candidate_2", "margin", "diagnosis", "status",
)


def rank_candidates(model, features):
    scores = model.predict_proba(features)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    return model.classes_[order], np.take_along_axis(scores, order, axis=1)


def read_detection(path, folds):
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fold"] not in folds:
                continue
            key = (
                row["fold"], row["role"], row["run_id"],
                int(row["start_index"]), int(row["end_index"]),
            )
            prediction = int(row["prediction"])
            if key in results or prediction not in (0, 1):
                raise ValueError(f"Invalid or duplicate detection at {key}")
            results[key] = (prediction, int(row["label"]), int(row["fault_class"]))
    return results


def read_events(path):
    events = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            events[row["run_id"]].append(
                {key: int(row[key]) for key in
                 ("event_number", "fault_case", "start_index", "end_index_exclusive")}
            )
    for run_id, intervals in events.items():
        intervals.sort(key=lambda event: event["start_index"])
        previous_end = 0
        for event in intervals:
            start, end = event["start_index"], event["end_index_exclusive"]
            if not previous_end <= start < end:
                raise ValueError(f"{run_id}: invalid or overlapping fault intervals")
            previous_end = end
    return events


def classify_fold(args, fold, roles, feature_names, detection, directory):
    fold_dir = args.features_dir / f"fold_{fold}"
    held_out = [run_id for role in TEST_ROLES for run_id in roles[role]]
    if len(held_out) != len(set(held_out)) or set(held_out) & set(roles["fault_fit"]):
        raise ValueError(f"Fold {fold}: fitting and test runs overlap")
    features, metadata = load_windows(
        fold_dir / "fault_fit.npz", args.feature_set, len(feature_names), roles["fault_fit"]
    )
    fit = metadata["labels"] == 1
    labels = metadata["fault_classes"][fit]
    if set(labels) != set(FAULT_CLASSES):
        raise ValueError(f"Fold {fold}: the pure anomaly fitting windows must cover all six faults")

    model = fit_random_forest(features[fit], labels)
    joblib.dump(
        {"model": model, "feature_names": feature_names, "min_margin": args.min_margin},
        directory / f"model_{fold}.joblib", compress=3,
    )
    by_run = defaultdict(list)
    for role in TEST_ROLES:
        features, metadata = load_windows(
            fold_dir / f"{role}.npz", args.feature_set, len(feature_names), roles[role]
        )
        candidates, scores = rank_candidates(model, features)
        for index, run_id in enumerate(metadata["run_id"]):
            start = int(metadata["start_index"][index])
            end = int(metadata["end_index"][index])
            key = (fold, role, run_id, start, end)
            label = int(metadata["labels"][index])
            fault = int(metadata["fault_classes"][index])
            result = detection.pop(key, None)
            if result is None or result[1:] != (label, fault):
                raise ValueError(f"Detection predictions do not align with feature window {key}")
            by_run[run_id].append(
                {
                    "fold": fold,
                    "run_id": run_id,
                    "start_index": start,
                    "end_index": end,
                    "end_time_s": metadata["end_time_s"][index],
                    "fault_class": fault,
                    "candidate_1": int(candidates[index, 0]),
                    "score_1": float(scores[index, 0]),
                    "candidate_2": int(candidates[index, 1]),
                    "score_2": float(scores[index, 1]),
                    "margin": float(scores[index, 0] - scores[index, 1]),
                    "label": label,
                    "detection": result[0],
                }
            )
    return by_run, len(labels)


def alarm_starts(windows):
    """Two consecutive positives open an alarm; two negatives close it."""
    active = False
    ordered = sorted(windows, key=lambda row: row["end_index"])
    for positive, group in groupby(ordered, key=lambda row: row["detection"]):
        next(group)
        second = next(group, None)
        if second is None:
            continue
        if positive and not active:
            yield second
        active = bool(positive)


def diagnose_events(fold, by_run, events, sample_rate, minimum_margin):
    for run_id, windows in by_run.items():
        intervals = events.get(run_id, ())
        if not intervals:
            continue
        alarms = list(alarm_starts(windows))
        for event in intervals:
            start, end = event["start_index"], event["end_index_exclusive"]
            fault = event["fault_case"]
            alarm = next((row for row in alarms if start <= row["end_index"] < end), None)
            diagnosis = alarm["candidate_1"] if alarm and alarm["margin"] >= minimum_margin else None
            if alarm is None:
                status = "missed"
            elif diagnosis is None:
                status = "uncertain"
            else:
                status = "correct" if diagnosis == fault else "incorrect"
            yield {
                "fold": fold,
                "run_id": run_id,
                "event_number": event["event_number"],
                "fault_class": fault,
                "start_index": start,
                "end_index_exclusive": end,
                "alarm_index": alarm["end_index"] if alarm else None,
                "delay_s": (alarm["end_index"] - start) / sample_rate if alarm else None,
                "candidate_1": alarm["candidate_1"] if alarm else None,
                "candidate_2": alarm["candidate_2"] if alarm else None,
                "margin": alarm["margin"] if alarm else None,
                "diagnosis": diagnosis,
                "status": status,
            }


def classification_report(fold, predictions, fitting_windows=None):
    matrix = confusion_matrix(
        [row["fault_class"] for row in predictions],
        [row["candidate_1"] for row in predictions],
        labels=FAULT_CLASSES,
    )
    class_rows = []
    for index, fault in enumerate(FAULT_CLASSES):
        support, predicted = int(matrix[index].sum()), int(matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        class_rows.append(
            {
                "fold": fold, "fault_class": fault, "support": support, "predicted": predicted,
                "precision": safe_ratio(true_positive, predicted),
                "recall": safe_ratio(true_positive, support),
                "f1": safe_ratio(2 * true_positive, support + predicted),
                **{f"pred_F{label}": count for label, count in zip(FAULT_CLASSES, matrix[index])},
            }
        )
    supported = [row for row in class_rows if row["support"] > 0]
    report = {
        "fold": fold,
        "fit_anomaly_windows": fitting_windows,
        "evaluated_anomaly_windows": len(predictions),
        "supported_classes": len(supported),
        "accuracy": safe_ratio(int(matrix.trace()), len(predictions)),
        "macro_f1": float(np.mean([row["f1"] for row in supported])) if supported else None,
    }
    return report, class_rows, matrix


def event_report(fold, events):
    detected = sum(row["status"] != "missed" for row in events)
    correct = sum(row["status"] == "correct" for row in events)
    return {
        "fold": fold,
        "true_events": len(events),
        "detected_events": detected,
        "uncertain_events": sum(row["status"] == "uncertain" for row in events),
        "incorrect_events": sum(row["status"] == "incorrect" for row in events),
        "correctly_diagnosed_events": correct,
        "event_detection_recall": safe_ratio(detected, len(events)),
        "end_to_end_diagnosis_rate": safe_ratio(correct, len(events)),
    }


def plot_confusion(path, matrix):
    figure = Figure(figsize=(7, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    colored = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(colored, ax=axis, label="Test windows")
    ticks = range(len(FAULT_CLASSES))
    names = [f"F{value}" for value in FAULT_CLASSES]
    axis.set_xticks(ticks, labels=names)
    axis.set_yticks(ticks, labels=names)
    axis.set_xlabel("Predicted fault")
    axis.set_ylabel("True fault")
    axis.set_title("Fault classification on pure anomaly windows")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), va="center", ha="center",
                  color="white" if value > matrix.max() / 2 else "#132d42")
    figure.savefig(path, dpi=140)
    figure.clear()


def run_experiment(args, prediction_file, output_dir):
    with (args.features_dir / "feature_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    feature_names = manifest[f"feature_names_{args.feature_set}"]
    folds = [args.fold] if args.fold else list(manifest["folds"])
    if not folds or any(fold not in manifest["folds"] for fold in folds):
        raise ValueError("Requested folds are unavailable in the feature manifest")
    detection = read_detection(prediction_file, folds)
    events = read_events(args.prepared_dir / "events.csv")
    predictions, event_rows, metrics, class_rows, event_metrics = [], [], [], [], []

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fault-diagnosis-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        for fold in folds:
            by_run, fitting_windows = classify_fold(
                args, fold, manifest["folds"][fold], feature_names, detection, stage,
            )
            pure_faults = [
                row for rows in by_run.values() for row in rows
                if row["label"] == 1 and row["fault_class"] in FAULT_CLASSES
            ]
            fold_events = list(
                diagnose_events(fold, by_run, events, manifest["sample_rate_hz"], args.min_margin)
            )
            report, by_class, _ = classification_report(fold, pure_faults, fitting_windows)
            predictions.extend(pure_faults)
            event_rows.extend(fold_events)
            metrics.append(report)
            class_rows.extend(by_class)
            event_metrics.append(event_report(fold, fold_events))
        if detection:
            raise ValueError("Detection predictions contain extra windows in the selected folds")

        pooled, pooled_classes, matrix = classification_report("pooled", predictions)
        pooled_events = event_report("pooled", event_rows)
        if len(folds) > 1:
            metrics.append(pooled)
            class_rows.extend(pooled_classes)
            event_metrics.append(pooled_events)

        write_csv(stage / "predictions.csv", WINDOW_FIELDS,
                  ({key: row[key] for key in WINDOW_FIELDS} for row in predictions))
        write_csv(stage / "class_metrics.csv", tuple(class_rows[0]), class_rows)
        write_csv(stage / "event_diagnoses.csv", EVENT_FIELDS, event_rows)
        write_csv(stage / "event_metrics.csv", tuple(event_metrics[0]), event_metrics)
        write_csv(stage / "metrics.csv", tuple(metrics[0]), metrics)
        plot_confusion(stage / "confusion_matrix.png", matrix)
        (stage / "experiment.json").write_text(
            json.dumps(
                {
                    "feature_set": args.feature_set, "folds": folds,
                    "training": "pure anomaly windows from fault_fit",
                    "macro_f1_classes": "fault classes with true test support",
                    "detection_predictions": prediction_file.as_posix(),
                    "alarm_open_windows": 2, "alarm_close_windows": 2,
                    "diagnosis_min_top_two_margin": args.min_margin,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        target_metrics = output_dir / "metrics.csv"
        target_metrics.unlink(missing_ok=True)
        for path in stage.iterdir():
            if path.name != target_metrics.name:
                path.replace(output_dir / path.name)
        (stage / target_metrics.name).replace(target_metrics)
    return metrics, pooled_events


def main():
    parser = build_parser(__doc__, include_quantile=False)
    parser.add_argument("--predictions-file", type=Path, help="binary detection predictions CSV")
    parser.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN)
    args = parser.parse_args()
    if not 0 <= args.min_margin <= 1:
        parser.error("--min-margin must be between 0 and 1")

    variant = f"{args.feature_set}_{args.fold}" if args.fold else args.feature_set
    output_dir = args.output_dir or PROJECT_DIR / "outputs" / "fault_classifier" / variant
    predictions = args.predictions_file or (
        PROJECT_DIR / "outputs" / "random_forest" / args.feature_set / "predictions.csv"
    )
    try:
        metrics, events = run_experiment(args, predictions, output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(status=1, message=f"Fault diagnosis failed: {error}\n")

    for row in metrics:
        macro_f1 = row["macro_f1"]
        f1_text = f"{macro_f1:.4f}" if macro_f1 is not None else "N/A"
        print(f"{row['fold']}: {row['evaluated_anomaly_windows']:,} fault windows, macro_f1={f1_text}")
    print(
        f"Events: {events['detected_events']}/{events['true_events']} detected, "
        f"{events['correctly_diagnosed_events']}/{events['true_events']} correctly diagnosed"
    )
    display_path = output_dir.resolve()
    if display_path.is_relative_to(PROJECT_DIR):
        display_path = display_path.relative_to(PROJECT_DIR)
    print(f"Output: {display_path.as_posix()}")


if __name__ == "__main__":
    main()
