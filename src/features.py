"""Turn prepared Cranfield runs into fold-specific, causal window features.

Each fold exports one NPZ per split role. X_last and X_stats are model inputs.
labels, fault_classes, window_status, run_id and timestamps are metadata.
Mixed/recovery windows retain their features for replay and use label -1.
"""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PREPARED_DIR = PROJECT_DIR / "outputs" / "prepared"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "features"
SPLIT_ROLES = ("normal_fit", "normal_calibration", "normal_test", "fault_fit", "fault_test")
STATISTICS = ("last", "mean", "std", "range", "slope")
WINDOW_STATUSES = ("normal", "anomaly", "mixed", "recovery")


@dataclass(frozen=True)
class Run:
    signals: np.ndarray
    labels: np.ndarray
    fault_classes: np.ndarray


@dataclass(frozen=True)
class Scaler:
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    scale: np.ndarray

    def transform(self, signals):
        filled = np.where(np.isfinite(signals), signals, self.median)
        return (filled - self.mean) / self.scale


def read_protocol(prepared_dir):
    with (prepared_dir / "splits.json").open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    sample_rate = protocol["sample_rate_hz"]
    if type(sample_rate) is not int or sample_rate < 1:
        raise ValueError("splits.json must specify a positive integer sample_rate_hz")
    folds = protocol["folds"]
    if not isinstance(folds, dict) or not folds:
        raise ValueError("splits.json must contain at least one fold")

    all_run_ids = None
    outer_test = Counter()
    for fold, groups in folds.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", fold):
            raise ValueError(f"Invalid fold name: {fold!r}")
        if not isinstance(groups, dict) or set(groups) != set(SPLIT_ROLES):
            raise ValueError(f"Fold {fold} must contain the five prepared split roles")
        fold_ids = []
        for role in SPLIT_ROLES:
            ids = groups[role]
            if not isinstance(ids, list) or not ids:
                raise ValueError(f"Fold {fold}: {role} must contain at least one run")
            if not all(
                isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", run_id)
                for run_id in ids
            ):
                raise ValueError(f"Fold {fold}: invalid run ID in {role}")
            fold_ids.extend(ids)
        unique_ids = set(fold_ids)
        if len(unique_ids) != len(fold_ids):
            raise ValueError(f"Fold {fold}: runs overlap within or between split roles")
        if all_run_ids is None:
            all_run_ids = unique_ids
        elif unique_ids != all_run_ids:
            raise ValueError(f"Fold {fold}: expected the same set of runs as the other folds")
        outer_test.update(groups["normal_test"])
        outer_test.update(groups["fault_test"])

    if outer_test != Counter(all_run_ids):
        raise ValueError("Each run must appear exactly once in the outer test folds")
    return sample_rate, folds, all_run_ids


def read_channels(prepared_dir):
    with (prepared_dir / "channels.csv").open(encoding="utf-8-sig", newline="") as handle:
        active = [
            (int(row["column"]), row["quantity"])
            for row in csv.DictReader(handle)
            if row["main_feature"] == "1"
        ]
    active.sort()
    if not active or len({column for column, _ in active}) != len(active):
        raise ValueError("channels.csv must identify the main signal columns unambiguously")
    if len({name for _, name in active}) != len(active):
        raise ValueError("channels.csv contains duplicate main signal names")
    return active


def load_run(path, channel_count):
    with np.load(path, allow_pickle=False) as archive:
        signals = archive["signals"]
        labels = archive["labels"]
        fault_classes = archive["fault_classes"]
    if signals.ndim != 2 or signals.shape[1] != channel_count or len(signals) == 0:
        raise ValueError(f"{path.name}: expected a nonempty signal matrix with {channel_count} columns")
    if not np.isrealobj(signals) or not np.issubdtype(signals.dtype, np.number):
        raise ValueError(f"{path.name}: signals must contain real numbers")
    if labels.shape != (len(signals),) or fault_classes.shape != labels.shape:
        raise ValueError(f"{path.name}: point labels and signal rows do not align")
    if not np.isin(labels, (-1, 0, 1)).all():
        raise ValueError(f"{path.name}: invalid point labels")
    anomalous = labels == 1
    if (
        not np.isin(fault_classes[anomalous], (1, 2, 3, 4, 5, 6)).all()
        or not np.array_equal(fault_classes[~anomalous], labels[~anomalous])
    ):
        raise ValueError(f"{path.name}: invalid point fault classes")
    return Run(signals, labels, fault_classes)


def fit_scaler(normal_signals):
    finite = np.isfinite(normal_signals)
    if not finite.any(axis=0).all():
        missing = np.flatnonzero(~finite.any(axis=0)) + 1
        raise ValueError(f"Normal fitting data has no finite values in columns {missing.tolist()}")
    values = np.where(finite, normal_signals, np.nan)
    median = np.nanmedian(values, axis=0)
    filled = np.where(finite, values, median)
    mean = filled.mean(axis=0)
    std = filled.std(axis=0)
    constant = np.ptp(filled, axis=0) == 0
    mean[constant] = filled[0, constant]
    std[constant] = 0
    return Scaler(median, mean, std, np.where(std == 0, 1.0, std))


def window_run(run_id, run, signals, sample_rate, window_samples, step_samples):
    """Extract features ending at each window's last observed sample."""
    starts = np.arange(max(0, len(signals) - window_samples + 1), step=step_samples)
    offsets = np.arange(window_samples)
    ends = starts + window_samples - 1
    indices = starts[:, None] + offsets
    windows = signals[indices]

    # Least-squares slope in standardized signal units per second.
    time = (offsets - offsets.mean()) / sample_rate
    slope = np.einsum("ntc,t->nc", windows, time) / np.dot(time, time)
    last = signals[ends]
    features = np.concatenate(
        (last, windows.mean(axis=1), windows.std(axis=1), np.ptp(windows, axis=1), slope),
        axis=1,
    )

    point_labels = run.labels[indices]
    normal = (point_labels == 0).all(axis=1)
    anomaly = (point_labels == 1).all(axis=1)
    recovery = (point_labels == -1).any(axis=1)
    status = np.full(len(starts), "mixed", dtype="<U8")
    status[normal] = "normal"
    status[anomaly] = "anomaly"
    status[recovery] = "recovery"

    labels = np.full(len(starts), -1, dtype=np.int8)
    labels[normal] = 0
    labels[anomaly] = 1
    fault_classes = np.full(len(starts), -1, dtype=np.int8)
    fault_classes[normal] = 0
    end_classes = run.fault_classes[ends]
    same_class = (run.fault_classes[indices] == end_classes[:, None]).all(axis=1)
    fault_classes[anomaly & same_class] = end_classes[anomaly & same_class]

    return {
        "X_last": last,
        "X_stats": features,
        "labels": labels,
        "fault_classes": fault_classes,
        "window_status": status,
        "run_id": np.full(len(starts), run_id),
        "start_index": starts,
        "end_index": ends,
        "end_time_s": ends / sample_rate,
    }


def imputed_points(runs, channels):
    for run_id, run in sorted(runs.items()):
        samples, columns = np.nonzero(~np.isfinite(run.signals))
        for sample, index in zip(samples, columns):
            column, name = channels[index]
            yield run_id, sample, column, name


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def write_fold(output_dir, fold_name, groups, runs, channels, sample_rate, window, step):
    fold_dir = output_dir / f"fold_{fold_name}"
    fold_dir.mkdir()
    for role in ("normal_fit", "normal_calibration", "normal_test"):
        for run_id in groups[role]:
            if (runs[run_id].labels != 0).any():
                raise ValueError(f"Fold {fold_name}: {run_id} is not a pure normal run")
    fit_signals = np.concatenate([runs[run_id].signals for run_id in groups["normal_fit"]])
    scaler = fit_scaler(fit_signals)
    np.savez_compressed(
        fold_dir / "scaler.npz",
        channel_names=np.array([name for _, name in channels]),
        median=scaler.median,
        mean=scaler.mean,
        std=scaler.std,
        scale=scaler.scale,
        fit_run_ids=np.array(groups["normal_fit"]),
    )
    for role in SPLIT_ROLES:
        batches = []
        for run_id in groups[role]:
            run = runs[run_id]
            normalized = scaler.transform(run.signals)
            batch = window_run(run_id, run, normalized, sample_rate, window, step)
            batches.append(batch)
        combined = {
            name: np.concatenate([batch[name] for batch in batches], axis=0)
            for name in batches[0]
        }
        np.savez_compressed(fold_dir / f"{role}.npz", **combined)
        counts = Counter(combined["window_status"])
        yield (
            fold_name, role, len(batches), len(combined["labels"]),
            *(counts[status] for status in WINDOW_STATUSES),
        )


def export_features(prepared_dir, output_dir, window_seconds, step_seconds):
    sample_rate, folds, run_ids = read_protocol(prepared_dir)
    channels = read_channels(prepared_dir)
    runs = {
        run_id: load_run(prepared_dir / "runs" / f"{run_id}.npz", len(channels))
        for run_id in sorted(run_ids)
    }
    window_samples, step_samples = sample_rate * window_seconds, sample_rate * step_seconds
    if window_samples < 2 or step_samples < 1:
        raise ValueError("Window length must contain at least two samples and step must be positive")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".features-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)
        summary = []
        for fold, groups in folds.items():
            summary.extend(
                write_fold(stage, fold, groups, runs, channels, sample_rate, window_samples,
                           step_samples)
            )
        write_csv(
            stage / "summary.csv",
            ("fold", "role", "runs", "windows", *WINDOW_STATUSES),
            summary,
        )
        write_csv(
            stage / "imputed_points.csv",
            ("run_id", "sample_index", "channel_column", "channel_name"),
            imputed_points(runs, channels),
        )
        manifest = stage / "feature_manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "sample_rate_hz": sample_rate,
                    "window_seconds": window_seconds,
                    "step_seconds": step_seconds,
                    "window_samples": window_samples,
                    "step_samples": step_samples,
                    "window_end_is_inclusive": True,
                    "channel_names": [name for _, name in channels],
                    "feature_names_last": [f"last__{name}" for _, name in channels],
                    "feature_names_stats": [
                        f"{statistic}__{name}" for statistic in STATISTICS for _, name in channels
                    ],
                    "folds": folds,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        # Publish the manifest last so an incomplete export is identifiable.
        target_manifest = output_dir / manifest.name
        target_manifest.unlink(missing_ok=True)
        for path in sorted(stage.rglob("*")):
            if path.is_file() and path != manifest:
                target = output_dir / path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        manifest.replace(target_manifest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--window-seconds", type=int, default=30)
    parser.add_argument("--step-seconds", type=int, default=5)
    args = parser.parse_args()

    try:
        summary = export_features(
            args.prepared_dir, args.output_dir, args.window_seconds, args.step_seconds
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(status=1, message=f"Feature extraction failed: {error}\n")

    test_rows = [row for row in summary if row[1] in ("normal_test", "fault_test")]
    print(f"Folds: {len({row[0] for row in summary})}")
    print(f"Outer test windows: {sum(row[3] for row in test_rows):,}")
    output_path = args.output_dir.resolve()
    if output_path.is_relative_to(PROJECT_DIR):
        output_path = output_path.relative_to(PROJECT_DIR)
    print(f"Output: {output_path.as_posix()}")


if __name__ == "__main__":
    main()
