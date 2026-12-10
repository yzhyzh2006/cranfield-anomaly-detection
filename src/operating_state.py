"""Fold-local normal/F1–F6 operating-state expert for agent replay."""

import json

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


def _pressure_features(run_ids, starts, ends, prepared_dir):
    pressure_by_run = {}
    for run_id in sorted(set(str(value) for value in run_ids)):
        with np.load(prepared_dir / "runs" / f"{run_id}.npz", allow_pickle=False) as archive:
            pressure_by_run[run_id] = archive["pt417_pressure"]
    rows = []
    for run_id, start, end in zip(run_ids, starts, ends):
        values = pressure_by_run[str(run_id)][int(start):int(end) + 1]
        if len(values) != int(end) - int(start) + 1 or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid PT417 window for run {run_id}, indices {start}:{end}")
        time = np.arange(len(values), dtype=float)
        centered_time = time - time.mean()
        slope = float(centered_time @ (values - values.mean()) / (centered_time @ centered_time))
        rows.append((values[-1], values.mean(), values.std(), values.max() - values.min(), slope))
    return np.asarray(rows, dtype=float)


def fit_f6_pressure_gate(means, targets, calibration_means):
    """Use the gap between observed non-F6 pressures and the F6 lower tail."""
    negative = max(float(means[~targets].max()), float(calibration_means.max()))
    positive = float(np.quantile(means[targets], 0.05))
    return (negative + positive) / 2 if positive > negative else None


def score_operating_states(features_dir, splits_path, calibration_quantile=0.01):
    folds = json.loads(splits_path.read_text(encoding="utf-8"))["folds"]
    results = {}
    for fold, roles in folds.items():
        directory = features_dir / f"fold_{fold}"
        train_ids = set(roles["normal_fit"] + roles["fault_fit"])
        held_out = set(roles["normal_calibration"] + roles["normal_test"] + roles["fault_test"])
        if train_ids & held_out:
            raise ValueError(f"Overlapping training and evaluation runs in fold {fold}")
        features, targets, pressure_features, f6_targets = [], [], [], []
        normal_fit_pressure_means = []
        for role in ("normal_fit", "fault_fit"):
            with np.load(directory / f"{role}.npz") as archive:
                if set(archive["run_id"]) != set(roles[role]):
                    raise ValueError(f"Run membership mismatch in {fold}/{role}")
                labels = archive["labels"]
                valid = np.isin(labels, [0, 1])
                auxiliary = _pressure_features(
                    archive["run_id"], archive["start_index"], archive["end_index"], features_dir.parent / "prepared"
                )
                fault_classes = archive["fault_classes"]
                features.append(archive["X_stats"][valid])
                targets.append(np.where(labels[valid] == 0, 0, fault_classes[valid]))
                pressure_features.append(auxiliary[valid])
                f6_targets.append((labels[valid] == 1) & (fault_classes[valid] == 6))
                if role == "normal_fit":
                    normal_fit_pressure_means.append(auxiliary[valid & (labels == 0), 1])
        model = ExtraTreesClassifier(n_estimators=120, min_samples_leaf=4,
                                     class_weight="balanced", random_state=42, n_jobs=2)
        model.fit(np.concatenate(features), np.concatenate(targets))
        if list(model.classes_) != list(range(7)):
            raise ValueError(f"Expected normal and six fault classes in fold {fold}")
        f6_model = ExtraTreesClassifier(n_estimators=120, min_samples_leaf=4,
                                        class_weight="balanced", random_state=43, n_jobs=2)
        f6_model.fit(np.concatenate(pressure_features), np.concatenate(f6_targets))
        if list(f6_model.classes_) != [False, True]:
            raise ValueError(f"Expected both F6 and non-F6 training windows in fold {fold}")
        pressure_threshold = float(np.quantile(np.concatenate(normal_fit_pressure_means), 0.99))
        with np.load(directory / "normal_calibration.npz") as archive:
            if set(archive["run_id"]) != set(roles["normal_calibration"]):
                raise ValueError(f"Run membership mismatch in {fold}/normal_calibration")
            auxiliary = _pressure_features(
                archive["run_id"], archive["start_index"], archive["end_index"], features_dir.parent / "prepared"
            )
            calibration_scores = model.predict_proba(archive["X_stats"])[:, 0]
            f6_probabilities = f6_model.predict_proba(auxiliary)[:, 1]
            normal_mask = archive["labels"] == 0
            if not np.any(normal_mask):
                raise ValueError(f"No normal calibration windows in fold {fold}")
            normal_threshold = float(np.quantile(calibration_scores[normal_mask], calibration_quantile))
            f6_threshold = float(np.quantile(f6_probabilities[normal_mask], 0.99))
            pressure_gate = fit_f6_pressure_gate(
                np.concatenate(pressure_features)[:, 1], np.concatenate(f6_targets),
                auxiliary[normal_mask, 1],
            )
        for role in ("normal_test", "fault_test"):
            with np.load(directory / f"{role}.npz") as archive:
                runs = archive["run_id"]
                if set(runs) != set(roles[role]):
                    raise ValueError(f"Run membership mismatch in {fold}/{role}")
                auxiliary = _pressure_features(
                    archive["run_id"], archive["start_index"], archive["end_index"], features_dir.parent / "prepared"
                )
                scores = model.predict_proba(archive["X_stats"])
                f6_scores = f6_model.predict_proba(auxiliary)[:, 1]
                for run, start, end, row, f6_score, pressure_row in zip(
                    runs, archive["start_index"], archive["end_index"], scores, f6_scores, auxiliary
                ):
                    key = (fold, role, str(run), int(start), int(end))
                    best = 1 + int(np.argmax(row[1:]))
                    results[key] = {"normal_score": float(row[0]), "normal_threshold": normal_threshold,
                                    "calibration_quantile": calibration_quantile,
                                    "top_fault": f"F{best}", "top_fault_score": float(row[best]),
                                    "fault_scores": {f"F{class_id}": float(row[class_id])
                                                    for class_id in range(1, 7)},
                                    "f6_score": float(f6_score), "f6_threshold": f6_threshold,
                                    "pt417_mean": float(pressure_row[1]),
                                    "pt417_f6_gate": pressure_gate,
                                    "pt417_threshold": pressure_threshold}
    return results
