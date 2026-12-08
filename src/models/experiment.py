"""Shared calibration, scoring, and reporting for window anomaly detectors."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score


PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FEATURES_DIR = PROJECT_DIR / "outputs" / "features"
DEFAULT_PREPARED_DIR = PROJECT_DIR / "outputs" / "prepared"
TEST_ROLES = ("normal_test", "fault_test")
PREDICTION_FIELDS = (
    "fold", "role", "run_id", "start_index", "end_index", "end_time_s",
    "window_status", "label", "fault_class", "score", "threshold", "prediction",
)


def load_windows(path, feature_set, feature_count, expected_runs):
    fields = ("labels", "fault_classes", "run_id", "start_index", "end_index",
              "end_time_s", "window_status")
    with np.load(path, allow_pickle=False) as archive:
        features = archive[f"X_{feature_set}"]
        metadata = {field: archive[field] for field in fields}

    if features.ndim != 2 or features.shape[1] != feature_count or not len(features):
        raise ValueError(f"{path.name}: expected nonempty {feature_count}-column features")
    if not np.isfinite(features).all():
        raise ValueError(f"{path.name}: features contain nonfinite values")
    if any(values.shape != (len(features),) for values in metadata.values()):
        raise ValueError(f"{path.name}: window metadata do not align with features")
    if set(metadata["run_id"]) != set(expected_runs):
        raise ValueError(f"{path.name}: run IDs differ from the feature manifest")
    if not np.isin(metadata["labels"], (-1, 0, 1)).all():
        raise ValueError(f"{path.name}: invalid window labels")
    return features, metadata


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def calibrate_threshold(detector, calibration, quantile):
    scores = detector.score(calibration)
    threshold = float(np.quantile(scores, quantile))
    return threshold, float(np.mean(scores > threshold))


def binary_metrics(labels, predictions):
    normal = labels == 0
    anomaly = labels == 1
    alarm = predictions == 1
    tn = int(np.count_nonzero(normal & ~alarm))
    fp = int(np.count_nonzero(normal & alarm))
    fn = int(np.count_nonzero(anomaly & ~alarm))
    tp = int(np.count_nonzero(anomaly & alarm))
    return {
        "evaluated_windows": tn + fp + fn + tp,
        "ignored_windows": int(np.count_nonzero(labels == -1)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": safe_ratio(tn + tp, tn + fp + fn + tp),
        "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn),
        "f1": safe_ratio(2 * tp, 2 * tp + fp + fn),
        "test_false_positive_rate": safe_ratio(fp, fp + tn),
    }


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_plot_metadata(prepared_dir):
    with (prepared_dir / "runs.csv").open(encoding="utf-8-sig", newline="") as handle:
        names = {row["run_id"]: row["source_variable"] for row in csv.DictReader(handle)}
    with (prepared_dir / "events.csv").open(encoding="utf-8-sig", newline="") as handle:
        events = list(csv.DictReader(handle))
    return names, events


def plot_scores(path, rows, events, fault_name, sample_rate, model_label, score_label):
    figure = Figure(figsize=(11, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    times = [row["end_time_s"] for row in rows]
    scores = [row["score"] for row in rows]
    threshold = rows[0]["threshold"]
    axis.plot(times, scores, color="#25618a", linewidth=0.9, label=f"{model_label} score")
    axis.axhline(threshold, color="#7a3d9d", linestyle="--", label="Calibration threshold")
    for index, event in enumerate(events):
        start = int(event["start_index"]) / sample_rate
        end = int(event["end_index_exclusive"]) / sample_rate
        axis.axvspan(start, end, color="#c54b35", alpha=0.19,
                     label="Labeled fault" if index == 0 else None)
    if threshold > 0 and max(scores) > threshold * 50:
        axis.set_yscale("symlog", linthresh=threshold)
    axis.set_title(f"Fold {rows[0]['fold']} / {fault_name}")
    axis.set_xlabel("Window end time (s)")
    axis.set_ylabel(score_label)
    axis.legend(loc="upper right")
    figure.savefig(path, dpi=140)
    figure.clear()


def evaluate_fold(output_dir, fold, roles, feature_names, args, fit_detector, *, supervised):
    features_dir = args.features_dir
    fold_dir = features_dir / f"fold_{fold}"
    fit, fit_metadata = load_windows(
        fold_dir / "normal_fit.npz", args.feature_set, len(feature_names), roles["normal_fit"]
    )
    calibration, calibration_metadata = load_windows(
        fold_dir / "normal_calibration.npz", args.feature_set, len(feature_names),
        roles["normal_calibration"],
    )
    if len(fit) < 2 or (fit_metadata["labels"] != 0).any():
        raise ValueError(f"Fold {fold}: expected at least two pure normal fitting windows")
    if (calibration_metadata["labels"] != 0).any():
        raise ValueError(f"Fold {fold}: threshold calibration must use only pure normal windows")
    fit_ids = set(roles["normal_fit"])
    if supervised:
        fault_fit_ids = set(roles["fault_fit"])
        if fit_ids & fault_fit_ids:
            raise ValueError(f"Fold {fold}: normal and fault fitting runs overlap")
        fit_ids.update(fault_fit_ids)
    calibration_ids = set(roles["normal_calibration"])
    test_ids = set(roles["normal_test"]) | set(roles["fault_test"])
    if fit_ids & calibration_ids or (fit_ids | calibration_ids) & test_ids:
        raise ValueError(f"Fold {fold}: fitting, calibration and test runs overlap")

    fit_labels = fit_metadata["labels"]
    if supervised:
        fault_fit, fault_metadata = load_windows(
            fold_dir / "fault_fit.npz", args.feature_set, len(feature_names), roles["fault_fit"]
        )
        eligible = fault_metadata["labels"] != -1
        fit = np.concatenate((fit, fault_fit[eligible]), axis=0)
        fit_labels = np.concatenate((fit_labels, fault_metadata["labels"][eligible]))

    detector = fit_detector(fit, fit_labels, args)
    threshold, calibration_fpr = calibrate_threshold(detector, calibration, args.quantile)
    detector.save(output_dir, fold, feature_names, threshold)

    rows = []
    for role in TEST_ROLES:
        features, metadata = load_windows(
            fold_dir / f"{role}.npz", args.feature_set, len(feature_names), roles[role]
        )
        scores = detector.score(features)
        for index, score in enumerate(scores):
            rows.append(
                {
                    "fold": fold,
                    "role": role,
                    "run_id": metadata["run_id"][index],
                    "start_index": metadata["start_index"][index],
                    "end_index": metadata["end_index"][index],
                    "end_time_s": metadata["end_time_s"][index],
                    "window_status": metadata["window_status"][index],
                    "label": metadata["labels"][index],
                    "fault_class": metadata["fault_classes"][index],
                    "score": score,
                    "threshold": threshold,
                    "prediction": int(score > threshold),
                }
            )

    labels = np.array([row["label"] for row in rows])
    scores = np.array([row["score"] for row in rows])
    valid = labels != -1
    metrics = {
        "fold": fold,
        "feature_set": args.feature_set,
        **detector.details,
        "threshold": threshold,
        "fit_windows": len(fit),
        "calibration_windows": len(calibration),
        "calibration_false_positive_rate": calibration_fpr,
        "average_precision": (
            float(average_precision_score(labels[valid], scores[valid])) if (labels == 1).any()
            else None
        ),
        **binary_metrics(labels, np.array([row["prediction"] for row in rows])),
    }
    return rows, metrics


def fault_recall_rows(predictions, fold):
    for fault_class in range(1, 7):
        matching = [
            row for row in predictions if row["label"] == 1 and row["fault_class"] == fault_class
        ]
        hits = sum(row["prediction"] for row in matching)
        yield {
            "fold": fold,
            "fault_class": fault_class,
            "positive_windows": len(matching),
            "detected_windows": hits,
            "recall": safe_ratio(hits, len(matching)),
        }


def run_experiment(args, output_dir, fit_detector, settings, model_label, score_label,
                   *, supervised=False):
    with (args.features_dir / "feature_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    feature_names = manifest[f"feature_names_{args.feature_set}"]
    folds = (args.fold,) if args.fold else tuple(manifest["folds"])
    if not folds or not all(fold in manifest["folds"] for fold in folds):
        raise ValueError(f"Requested fold is unavailable; found {list(manifest['folds'])}")
    names, events = read_plot_metadata(args.prepared_dir)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".experiment-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        charts = stage / "plots"
        charts.mkdir()
        predictions, metrics, recalls = [], [], []

        for fold in folds:
            roles = manifest["folds"][fold]
            rows, result = evaluate_fold(
                stage, fold, roles, feature_names, args, fit_detector, supervised=supervised,
            )
            predictions.extend(rows)
            metrics.append(result)
            recalls.extend(fault_recall_rows(rows, fold))

            # Pick the first fault run in the split manifest before inspecting its scores.
            plot_run = roles["fault_test"][0]
            plot_scores(
                charts / f"fold_{fold}.png",
                [row for row in rows if row["run_id"] == plot_run],
                [event for event in events if event["run_id"] == plot_run],
                names.get(plot_run, plot_run),
                manifest["sample_rate_hz"],
                model_label,
                score_label,
            )

        if len(folds) > 1:
            metrics.append(
                {
                    "fold": "pooled",
                    "feature_set": args.feature_set,
                    **binary_metrics(
                        np.array([row["label"] for row in predictions]),
                        np.array([row["prediction"] for row in predictions]),
                    ),
                }
            )
            recalls.extend(fault_recall_rows(predictions, "pooled"))

        write_csv(stage / "predictions.csv", PREDICTION_FIELDS, predictions)
        write_csv(stage / "fault_recall.csv", tuple(recalls[0]), recalls)
        settings_file = stage / "experiment.json"
        settings_file.write_text(
            json.dumps(
                {
                    **settings,
                    "feature_set": args.feature_set,
                    "folds": list(folds),
                    "threshold_quantile": args.quantile,
                    "prediction_rule": "score > threshold",
                    "pooled_average_precision": None,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        metrics_file = stage / "metrics.csv"
        write_csv(metrics_file, tuple(metrics[0]), metrics)

        # Publish metrics last so incomplete runs are identifiable.
        target_metrics = output_dir / metrics_file.name
        target_metrics.unlink(missing_ok=True)
        for path in sorted(stage.rglob("*")):
            if path.is_file() and path != metrics_file:
                target = output_dir / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        metrics_file.replace(target_metrics)
    return metrics

def build_parser(description, *, include_prepared_dir=True, include_quantile=True):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    if include_prepared_dir:
        parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--feature-set", choices=("last", "stats"), default="stats")
    parser.add_argument("--fold", choices=("A", "B", "C"), help="evaluate a single fold")
    if include_quantile:
        parser.add_argument("--quantile", type=float, default=0.99)
    return parser


def run_cli(parser, args, *, output_name, fit_detector, settings, model_label, score_label,
            supervised=False):
    if not 0 < args.quantile < 1:
        parser.error("--quantile must be between 0 and 1")

    variant = f"{args.feature_set}_{args.fold}" if args.fold else args.feature_set
    output_dir = args.output_dir or PROJECT_DIR / "outputs" / output_name / variant
    try:
        metrics = run_experiment(
            args, output_dir, fit_detector, settings, model_label, score_label,
            supervised=supervised,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(status=1, message=f"{model_label} experiment failed: {error}\n")

    for row in metrics:
        values = []
        for key in ("accuracy", "precision", "recall"):
            value = row[key]
            values.append(f"{key}={value:.4f}" if value is not None else f"{key}=N/A")
        print(f"{row['fold']}: {row['evaluated_windows']:,} windows, {', '.join(values)}")
    display_path = output_dir.resolve()
    if display_path.is_relative_to(PROJECT_DIR):
        display_path = display_path.relative_to(PROJECT_DIR)
    print(f"Output: {display_path.as_posix()}")
