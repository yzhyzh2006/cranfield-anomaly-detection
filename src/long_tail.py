"""Measure how reduced anomaly support changes random forest detection."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

if __package__:
    from .models.experiment import (
        PROJECT_DIR, TEST_ROLES, binary_metrics, build_parser, calibrate_threshold, load_windows,
        safe_ratio, write_csv,
    )
    from .models.random_forest import CLASS_WEIGHT, RANDOM_STATE, RandomForestDetector
else:
    from models.experiment import (
        PROJECT_DIR, TEST_ROLES, binary_metrics, build_parser, calibrate_threshold, load_windows,
        safe_ratio, write_csv,
    )
    from models.random_forest import CLASS_WEIGHT, RANDOM_STATE, RandomForestDetector


DEFAULT_SEEDS = (42, 43, 44)
RETENTION_LEVELS = (100, 50, 25)
FIT_ROLES = ("normal_fit", "fault_fit")
SUMMARY_METRICS = ("accuracy", "precision", "recall", "f1", "test_false_positive_rate")


@dataclass(frozen=True)
class FoldData:
    name: str
    normal_fit: np.ndarray
    fault_fit: np.ndarray
    fault_metadata: dict
    calibration: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    test_classes: np.ndarray


def load_fold(features_dir, fold, roles, feature_set, feature_count):
    groups = (*FIT_ROLES, "normal_calibration", *TEST_ROLES)
    ids = [run_id for role in groups for run_id in roles[role]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Fold {fold}: fitting, calibration and test runs overlap")

    data = {
        role: load_windows(features_dir / f"fold_{fold}" / f"{role}.npz",
                           feature_set, feature_count, roles[role])
        for role in groups
    }
    for role in ("normal_fit", "normal_calibration"):
        if (data[role][1]["labels"] != 0).any():
            raise ValueError(f"Fold {fold}: {role} must contain pure normal windows")

    return FoldData(
        name=fold,
        normal_fit=data["normal_fit"][0],
        fault_fit=data["fault_fit"][0],
        fault_metadata=data["fault_fit"][1],
        calibration=data["normal_calibration"][0],
        test=np.concatenate([data[role][0] for role in TEST_ROLES]),
        test_labels=np.concatenate([data[role][1]["labels"] for role in TEST_ROLES]),
        test_classes=np.concatenate([data[role][1]["fault_classes"] for role in TEST_ROLES]),
    )


def sample_training_windows(metadata, step_samples, retention, seed):
    """Retain normal windows and one contiguous block in each anomaly stretch."""
    labels = metadata["labels"]
    run_ids = metadata["run_id"]
    classes = metadata["fault_classes"]
    ends = metadata["end_index"]
    selected = labels == 0
    if retention == 100:
        return selected | (labels == 1)

    rng = np.random.default_rng(seed)
    for fault_class in np.unique(classes[labels == 1]):
        in_class = (labels == 1) & (classes == fault_class)
        for run_id in np.unique(run_ids[in_class]):
            indices = np.flatnonzero(in_class & (run_ids == run_id))
            ordered = indices[np.argsort(ends[indices], kind="stable")]
            gaps = np.flatnonzero(np.diff(ends[ordered]) != step_samples) + 1
            for block in np.split(ordered, gaps):
                size = max(1, round(len(block) * retention / 100))
                # The same seed nests the 25% block inside the 50% block.
                offset = int(rng.random() * (len(block) - size + 1))
                selected[block[offset:offset + size]] = True
    return selected


def training_counts(metadata, selected, trial):
    actual = metadata["labels"] == 1
    for fault_class in range(1, 7):
        available = actual & (metadata["fault_classes"] == fault_class)
        available_count = int(np.count_nonzero(available))
        retained_count = int(np.count_nonzero(available & selected))
        yield {
            **trial,
            "fault_class": fault_class,
            "available_anomaly_windows": available_count,
            "retained_anomaly_windows": retained_count,
            "actual_retention": safe_ratio(retained_count, available_count),
        }


def fault_recall(labels, classes, predictions, trial):
    for fault_class in range(1, 7):
        matches = (labels == 1) & (classes == fault_class)
        support = int(np.count_nonzero(matches))
        hits = int(np.count_nonzero(matches & predictions))
        yield {
            **trial,
            "fault_class": fault_class,
            "positive_test_windows": support,
            "detected_test_windows": hits,
            "recall": safe_ratio(hits, support),
        }


def run_trial(folds, step_samples, retention, seed, weighted, quantile):
    trial = {
        "retention_pct": retention,
        "sample_seed": seed,
        "class_weight": CLASS_WEIGHT if weighted else "none",
    }
    metrics, counts, recalls, predictions_by_fold = [], [], [], []
    for fold in folds:
        selected = sample_training_windows(fold.fault_metadata, step_samples, retention, seed)
        fault_labels = fold.fault_metadata["labels"]
        fit = np.concatenate((fold.normal_fit, fold.fault_fit[selected]))
        fit_labels = np.concatenate(
            (np.zeros(len(fold.normal_fit), dtype=np.int8), fault_labels[selected])
        )
        detector = RandomForestDetector(
            fit, fit_labels, class_weight=CLASS_WEIGHT if weighted else None,
        )
        threshold, calibration_fpr = calibrate_threshold(detector, fold.calibration, quantile)
        predictions = detector.score(fold.test) > threshold
        predictions_by_fold.append(predictions)

        fold_trial = {**trial, "fold": fold.name}
        metrics.append(
            {
                **fold_trial,
                "fit_normal_windows": detector.details["fit_normal_windows"],
                "fit_anomaly_windows": detector.details["fit_anomaly_windows"],
                "actual_retention": safe_ratio(
                    detector.details["fit_anomaly_windows"], np.count_nonzero(fault_labels == 1)
                ),
                "threshold": threshold,
                "calibration_false_positive_rate": calibration_fpr,
                **binary_metrics(fold.test_labels, predictions),
            }
        )
        counts.extend(training_counts(fold.fault_metadata, selected, fold_trial))
        recalls.extend(fault_recall(fold.test_labels, fold.test_classes, predictions, fold_trial))

    labels = np.concatenate([fold.test_labels for fold in folds])
    classes = np.concatenate([fold.test_classes for fold in folds])
    all_predictions = np.concatenate(predictions_by_fold)
    pooled = {**trial, "fold": "pooled"}
    metrics.append({**pooled, **binary_metrics(labels, all_predictions)})
    recalls.extend(fault_recall(labels, classes, all_predictions, pooled))
    return metrics, counts, recalls


def summarize(rows, keys, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, group in groups.items():
        result = {**dict(zip(keys, key)), "trials": len(group)}
        for column in columns:
            values = [row.get(column) for row in group if row.get(column) is not None]
            result[f"{column}_mean"] = float(np.mean(values)) if values else None
            result[f"{column}_std"] = float(np.std(values)) if len(values) > 1 else None
        summary.append(result)
    return summary


def plot_recall(path, summary):
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for weight, label, color in (
        (CLASS_WEIGHT, "Balanced class weights", "#25618a"),
        ("none", "No class weights", "#be573d"),
    ):
        rows = sorted(
            (row for row in summary if row["fold"] == "pooled" and row["class_weight"] == weight),
            key=lambda row: row["retention_pct"],
        )
        axis.errorbar(
            [row["retention_pct"] for row in rows],
            [row["recall_mean"] for row in rows],
            yerr=[row["recall_std"] or 0 for row in rows],
            marker="o", capsize=4, label=label, color=color,
        )
    axis.set_xticks(sorted(RETENTION_LEVELS))
    axis.set_xlabel("Nominal share of anomaly training windows retained (%)")
    axis.set_ylabel("Recall on the fixed outer test windows")
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_ylim(0, 1)
    axis.legend()
    figure.savefig(path, dpi=140)
    figure.clear()


def run_experiment(args, output_dir):
    with (args.features_dir / "feature_manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    selected_folds = [args.fold] if args.fold else list(manifest["folds"])
    feature_count = len(manifest[f"feature_names_{args.feature_set}"])
    step_samples = manifest["step_samples"]
    if type(step_samples) is not int or step_samples < 1:
        raise ValueError("The feature manifest must contain a positive integer step_samples")
    folds = [
        load_fold(args.features_dir, name, manifest["folds"][name], args.feature_set, feature_count)
        for name in selected_folds
    ]
    if not folds:
        raise ValueError("No folds are available in the feature manifest")

    conditions = [(100, None, True)]
    conditions.extend(
        (retention, seed, weighted)
        for retention in RETENTION_LEVELS[1:]
        for seed in args.seeds
        for weighted in (True, False)
    )
    metrics, counts, recalls = [], [], []
    for retention, seed, weighted in conditions:
        rows, training, faults = run_trial(
            folds, step_samples, retention, seed, weighted, args.quantile,
        )
        metrics.extend(rows)
        counts.extend(training)
        recalls.extend(faults)
        recall = rows[-1]["recall"]
        recall_text = f"{recall:.2%}" if recall is not None else "N/A"
        print(
            f"{retention}% | seed={seed if seed is not None else 'all'} | "
            f"class_weight={rows[-1]['class_weight']} | test recall={recall_text}",
            flush=True,
        )

    summary_keys = ("retention_pct", "class_weight", "fold")
    summary = summarize(metrics, summary_keys, SUMMARY_METRICS)
    fault_summary = summarize(recalls, (*summary_keys, "fault_class"), ("recall",))
    tables = (
        ("metrics_by_seed.csv", metrics),
        ("training_counts.csv", counts),
        ("fault_recall_by_seed.csv", recalls),
        ("fault_recall_summary.csv", fault_summary),
        ("summary.csv", summary),
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".long-tail-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        for filename, rows in tables:
            write_csv(stage / filename, tuple(rows[0]), rows)
        plot_recall(stage / "recall_by_retention.png", summary)
        (stage / "experiment.json").write_text(
            json.dumps(
                {
                    "feature_set": args.feature_set,
                    "folds": selected_folds,
                    "retention_pct": RETENTION_LEVELS,
                    "sampling_seeds": args.seeds,
                    "random_forest_seed": RANDOM_STATE,
                    "threshold_quantile": args.quantile,
                    "sampling_unit": "one contiguous block per training run and anomaly stretch",
                    "metrics_std": "population standard deviation across sampling seeds",
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        marker = output_dir / "summary.csv"
        marker.unlink(missing_ok=True)
        for path in stage.iterdir():
            if path.name != marker.name:
                path.replace(output_dir / path.name)
        (stage / marker.name).replace(marker)


def main():
    parser = build_parser(__doc__, include_prepared_dir=False)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()
    if not 0 < args.quantile < 1:
        parser.error("--quantile must be between 0 and 1")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must be distinct nonnegative integers")
    variant = f"{args.feature_set}_{args.fold}" if args.fold else args.feature_set
    output_dir = args.output_dir or PROJECT_DIR / "outputs" / "long_tail" / variant
    try:
        run_experiment(args, output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(status=1, message=f"Long-tail experiment failed: {error}\n")
    display_path = output_dir.resolve()
    if display_path.is_relative_to(PROJECT_DIR):
        display_path = display_path.relative_to(PROJECT_DIR)
    print(f"Output: {display_path.as_posix()}")


if __name__ == "__main__":
    main()
