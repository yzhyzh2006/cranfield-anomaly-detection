"""Join the team's exported model scores and replay the tool-calling agent."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import warnings
from datetime import datetime, timezone
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import joblib
import sklearn

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from cranfield_agent.agent import PROMPT_VERSION, ToolCallingAgent, fixed_rule
from cranfield_agent.replay import alarm_starts as replay_alarm_starts, evaluate, load_annotations
from src.operating_state import score_operating_states


DETECTOR_FILES = {
    "rf": PROJECT_DIR / "outputs/random_forest/stats/predictions.csv",
    "pca": PROJECT_DIR / "outputs/pca/stats/predictions.csv",
    "isolation_forest": PROJECT_DIR / "outputs/isolation_forest/stats/predictions.csv",
}
FAULT_FILE = PROJECT_DIR / "outputs/fault_classifier/stats/predictions.csv"
PREPARED_DIR = PROJECT_DIR / "outputs/prepared"
FEATURES_DIR = PROJECT_DIR / "outputs/features"
OUTPUT_DIR = PROJECT_DIR / "outputs/agent/stats"
MODEL_SKLEARN_VERSION = "1.9.1"
KEY_FIELDS = ("fold", "role", "run_id", "start_index", "end_index")
META_FIELDS = ("end_time_s", "window_status", "label", "fault_class")


def csv_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def key_from_row(row):
    return (row["fold"], row["role"], row["run_id"], int(row["start_index"]), int(row["end_index"]))


def load_detector_rows(paths=DETECTOR_FILES):
    joined = {}
    for detector, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {detector} prediction export: {path}")
        observed = set()
        for row in csv_rows(path):
            if row["role"] not in ("normal_test", "fault_test"):
                continue
            key = key_from_row(row)
            if key in observed:
                raise ValueError(f"Duplicate {detector} result for {key}")
            observed.add(key)
            if detector == "rf":
                joined[key] = {
                    "fold": key[0], "role": key[1], "run_id": key[2],
                    "start_index": key[3], "end_index": key[4],
                    "scores": {}, "thresholds": {}, "metadata": {field: row[field] for field in META_FIELDS},
                }
            elif key not in joined:
                raise ValueError(f"{detector} contains a window missing from the RF export: {key}")
            record = joined[key]
            if detector != "rf" and any(record["metadata"][field] != row[field] for field in META_FIELDS):
                raise ValueError(f"Ground-truth/window metadata disagree across model exports for {key}")
            record["scores"][detector] = float(row["score"])
            record["thresholds"][detector] = float(row["threshold"])
        if detector == "rf":
            reference_keys = observed
        elif observed != reference_keys:
            missing = len(reference_keys - observed)
            extra = len(observed - reference_keys)
            raise ValueError(f"{detector} export does not align with RF (missing={missing}, extra={extra})")
    for key, row in joined.items():
        if set(row["scores"]) != set(DETECTOR_FILES):
            raise ValueError(f"Incomplete detector scores at {key}")
        row["window_end_s"] = float(row["metadata"]["end_time_s"])
        row["truth"] = int(row["metadata"]["label"])
        row["fault_class"] = int(row["metadata"]["fault_class"])
    return joined


def load_fault_candidates(path=FAULT_FILE):
    if not path.is_file():
        raise FileNotFoundError(f"Missing six-class prediction export: {path}")
    exported = {}
    for row in csv_rows(path):
        key = (row["fold"], "fault_test", row["run_id"], int(row["start_index"]), int(row["end_index"]))
        if key in exported:
            raise ValueError(f"Duplicate fault-class prediction for {key}")
        # Deliberately omit row['fault_class']: it is the held-out ground truth.
        exported[key] = [
            {"fault_type": f"F{int(row['candidate_1'])}", "score": float(row["score_1"])},
            {"fault_type": f"F{int(row['candidate_2'])}", "score": float(row["score_2"])},
        ]

    # The team's diagnostic CSV intentionally contains only pure-anomaly
    # windows for classification metrics. Absence from that CSV reveals the
    # test label, so never use it as the online tool source. Instead run each
    # saved fold classifier over every test feature row without reading labels.
    result = {}
    for fold in ("A", "B", "C"):
        artifact_path = PROJECT_DIR / "outputs/fault_classifier/stats" / f"model_{fold}.joblib"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=Warning)
            artifact = joblib.load(artifact_path)
        model = artifact["model"]
        if list(artifact["feature_names"]) != json.loads(
            (FEATURES_DIR / "feature_manifest.json").read_text(encoding="utf-8")
        )["feature_names_stats"]:
            raise ValueError(f"Fault classifier feature order mismatch in fold {fold}")
        for role in ("normal_test", "fault_test"):
            path_features = FEATURES_DIR / f"fold_{fold}" / f"{role}.npz"
            with np.load(path_features, allow_pickle=False) as archive:
                features = archive["X_stats"]
                run_ids = archive["run_id"]
                starts = archive["start_index"]
                ends = archive["end_index"]
            scores = model.predict_proba(features)
            order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
            ranked_scores = np.take_along_axis(scores, order, axis=1)
            classes = model.classes_[order]
            for index, (run_id, start, end) in enumerate(zip(run_ids, starts, ends)):
                key = (fold, role, str(run_id), int(start), int(end))
                result[key] = [
                    {"fault_type": f"F{int(classes[index, rank])}", "score": float(ranked_scores[index, rank])}
                    for rank in range(2)
                ]

    disagreements = []
    for key, predictions in exported.items():
        actual = result.get(key)
        if actual is None:
            disagreements.append({"key": key, "issue": "exported key missing from all-window inference"})
        elif [item["fault_type"] for item in actual] != [item["fault_type"] for item in predictions] or any(
            not math.isclose(actual[i]["score"], predictions[i]["score"], rel_tol=1e-5, abs_tol=1e-7)
            for i in range(2)
        ):
            disagreements.append({"key": key, "exported": predictions, "inferred": actual})
    if disagreements:
        raise RuntimeError(
            f"All-window fault inference differs from {len(disagreements)} rows in the saved diagnostic export; "
            "check the scikit-learn version and classifier artifacts."
        )
    return result


def load_channel_metadata(path=PREPARED_DIR / "channels.csv"):
    rows = [row for row in csv_rows(path) if row["main_feature"] == "1"]
    rows.sort(key=lambda row: int(row["column"]))
    names = [row["quantity"] for row in rows]
    units = {row["quantity"]: row["unit"] for row in rows}
    if len(names) != 23 or len(set(names)) != len(names):
        raise ValueError("Expected 23 uniquely named main channels in channels.csv")
    return names, units


def load_selected_pca_evidence(records, candidate_keys, channel_names, outputs=PROJECT_DIR / "outputs"):
    """Reconstruct feature-wise PCA errors from each saved fold PCA model."""
    selected = {}
    by_fold_role = defaultdict(set)
    for key in candidate_keys:
        by_fold_role[(key[0], key[1])].add(key)
    for (fold, role), wanted in by_fold_role.items():
        feature_path = FEATURES_DIR / f"fold_{fold}" / f"{role}.npz"
        model_path = outputs / "pca" / "stats" / f"model_{fold}.npz"
        if not feature_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(f"Need PCA feature/model artifacts for fold {fold}, role {role}")
        with np.load(model_path, allow_pickle=False) as model, np.load(feature_path, allow_pickle=False) as data:
            means = model["scaler_mean"]
            scales = model["scaler_scale"]
            pca_mean = model["pca_mean"]
            components = model["pca_components"]
            x = data["X_stats"]
            run_ids = data["run_id"]
            starts = data["start_index"]
            ends = data["end_index"]
            row_indices = {}
            for index, (run_id, start, end) in enumerate(zip(run_ids, starts, ends)):
                key = (fold, role, str(run_id), int(start), int(end))
                if key in wanted:
                    row_indices[key] = index
            missing = wanted - set(row_indices)
            if missing:
                raise ValueError(f"PCA features missing {len(missing)} selected windows in fold {fold}/{role}")
            for key, index in row_indices.items():
                standardized = (x[index] - means) / scales
                centered = standardized - pca_mean
                reconstruction = centered @ components.T @ components + pca_mean
                squared_residual = np.square(standardized - reconstruction)
                per_channel = squared_residual.reshape(5, len(channel_names)).sum(axis=0)
                residual_total = float(per_channel.sum())
                expected = records[key]["scores"]["pca"]
                if not math.isclose(residual_total, expected, rel_tol=2e-5, abs_tol=1e-7):
                    raise ValueError(f"Reconstructed PCA score disagrees with export for {key}")
                selected[key] = {
                    "pca_residual_by_channel": {
                        name: float(value) for name, value in zip(channel_names, per_channel)
                    },
                    "standardized_deviation_by_channel": {
                        name: float(value) for name, value in zip(channel_names, x[index, :len(channel_names)])
                    },
                }
    return selected


def load_raw_runs(run_ids, path=PREPARED_DIR / "runs"):
    runs = {}
    for run_id in run_ids:
        file = path / f"{run_id}.npz"
        with np.load(file, allow_pickle=False) as data:
            runs[run_id] = (data["signals"], data["pt417_pressure"])
    return runs


def load_auxiliary_pressure_references():
    """PT417 reference from normal-fit signals only; no test labels or thresholds."""
    protocol = json.loads((PREPARED_DIR / "splits.json").read_text(encoding="utf-8"))
    references = {}
    for fold, roles in protocol["folds"].items():
        arrays = []
        for run_id in roles["normal_fit"]:
            with np.load(PREPARED_DIR / "runs" / f"{run_id}.npz", allow_pickle=False) as archive:
                arrays.append(archive["pt417_pressure"])
        values = np.concatenate(arrays)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError(f"Fold {fold}: no finite normal-fit PT417 measurements")
        references[fold] = {
            "source": "normal_fit only", "measurement_unit": "MPa",
            "minimum": float(values.min()), "maximum": float(values.max()),
            "median": float(np.median(values)),
            "p01": float(np.quantile(values, 0.01)), "p99": float(np.quantile(values, 0.99)),
            "note": "Descriptive reference, not a calibrated anomaly threshold. PT417 is an additional diagnostic channel excluded from the 23-channel detectors.",
        }
    return references


def load_review_thresholds(quantile=0.95, outputs=PROJECT_DIR / "outputs"):
    """Estimate a permissive agent-review gate from each fold's normal calibration run."""
    if not 0.90 <= quantile < 0.99:
        raise ValueError("Review quantile must be in [0.90, 0.99)")
    thresholds = {}
    compatibility = {}
    for fold in ("A", "B", "C"):
        feature_path = FEATURES_DIR / f"fold_{fold}" / "normal_calibration.npz"
        with np.load(feature_path, allow_pickle=False) as data:
            features = data["X_stats"]
        # Artifacts were trained in sklearn 1.9.1 while this workspace has 1.7.2.
        # Verify that each model reproduces its frozen q99 calibration threshold
        # before trusting any newly derived review threshold.
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            rf_artifact = joblib.load(outputs / "random_forest" / "stats" / f"model_{fold}.joblib")
            iso_artifact = joblib.load(outputs / "isolation_forest" / "stats" / f"model_{fold}.joblib")
        version_pairs = Counter()
        for item in captured:
            match = re.search(r"from version ([^ ]+) when using version ([^ ]+)", str(item.message))
            if match:
                runtime_version = match.group(2).rstrip(".")
                version_pairs[f"artifact={match.group(1)},runtime={runtime_version}"] += 1
        compatibility[fold] = dict(version_pairs)
        rf_scores = rf_artifact["model"].predict_proba(features)[:, 1]
        iso_scores = -iso_artifact["model"].score_samples(features)
        with np.load(outputs / "pca" / "stats" / f"model_{fold}.npz", allow_pickle=False) as model:
            standardized = (features - model["scaler_mean"]) / model["scaler_scale"]
            centered = standardized - model["pca_mean"]
            reconstruction = centered @ model["pca_components"].T @ model["pca_components"] + model["pca_mean"]
            pca_scores = np.square(standardized - reconstruction).sum(axis=1)
            saved_thresholds = {
                "rf": float(rf_artifact["threshold"]),
                "pca": float(model["threshold"]),
                "isolation_forest": float(iso_artifact["threshold"]),
            }
        calibration_scores = {"rf": rf_scores, "pca": pca_scores, "isolation_forest": iso_scores}
        reproduced = {name: float(np.quantile(values, 0.99)) for name, values in calibration_scores.items()}
        mismatches = {
            name: {"saved": saved_thresholds[name], "reproduced": reproduced[name]}
            for name in saved_thresholds
            if not math.isclose(saved_thresholds[name], reproduced[name], rel_tol=2e-5, abs_tol=1e-7)
        }
        if mismatches:
            raise RuntimeError(
                f"Fold {fold}: serialized model does not reproduce saved q99 calibration threshold; "
                f"sklearn artifact compatibility mismatch: {mismatches}. Refit/export under the current requirements."
            )
        thresholds[fold] = {
            name: float(np.quantile(values, quantile)) for name, values in calibration_scores.items()
        }
    return thresholds, {"quantile": quantile, "source": "normal_calibration only", "model_version_warnings": compatibility}


def validate_runtime_version(allow_mismatch=False):
    if sklearn.__version__ != MODEL_SKLEARN_VERSION and not allow_mismatch:
        raise RuntimeError(
            f"Saved estimators were trained with scikit-learn {MODEL_SKLEARN_VERSION}, "
            f"but runtime is {sklearn.__version__}. Recreate the project environment with "
            "pip install -r requirements.txt and rerun the project experiments before API evaluation."
        )
    return sklearn.__version__


def candidate_episodes(records, max_gap_s=10.0, max_episode_duration_s=300.0, review_thresholds=None):
    """Group nearby candidates into bounded five-minute review segments."""
    by_run = defaultdict(list)
    for key, row in records.items():
        thresholds = review_thresholds.get(key[0]) if review_thresholds else None
        if detector_vote_pattern(row, thresholds) > 0:
            by_run[(key[0], key[1], key[2])].append((key, row))
    episodes = []
    for run_key, values in sorted(by_run.items()):
        values.sort(key=lambda item: item[1]["window_end_s"])
        groups, current = [], []
        previous_time = None
        for item in values:
            current_time = item[1]["window_end_s"]
            segment_start = current[0][1]["window_end_s"] if current else current_time
            if current and (
                current_time - previous_time > max_gap_s
                or current_time - segment_start > max_episode_duration_s
            ):
                groups.append(current)
                current = []
            current.append(item)
            previous_time = current_time
        if current:
            groups.append(current)
        for number, group in enumerate(groups, 1):
            keys = [item[0] for item in group]
            votes = [
                detector_vote_pattern(item[1], review_thresholds.get(item[0][0]) if review_thresholds else None)
                for item in group
            ]
            baseline_votes = [detector_vote_pattern(item[1]) for item in group]
            peak_vote = max(votes)
            representative = group[0][0]
            start_time = group[0][1]["window_end_s"]
            end_time = group[-1][1]["window_end_s"]
            run_rows = [
                key for key, row in records.items()
                if key[:3] == run_key and start_time <= row["window_end_s"] <= end_time
            ]
            episode_id = f"{run_key[2]}_E{number:02d}"
            episodes.append({
                "episode_id": episode_id,
                "fold": run_key[0], "role": run_key[1], "run_id": run_key[2],
                "keys": sorted(run_rows, key=lambda key: records[key]["window_end_s"]),
                "candidate_keys": keys, "representative_key": representative,
                "start_time_s": start_time,
                "end_time_s": end_time,
                "duration_s": end_time - start_time,
                "window_count": len(run_rows), "candidate_window_count": len(group),
                "peak_detector_votes": peak_vote,
                "peak_baseline_votes": max(baseline_votes),
                "vote_pattern": votes[0],
            })
    return episodes


def select_candidate_budget(records, budget, review_thresholds=None, excluded_episode_ids=None):
    """Select episode representatives, balancing vote pattern and run identity."""
    episodes = candidate_episodes(records, review_thresholds=review_thresholds)
    budget = min(max(0, budget), len(episodes))
    selected = []
    excluded_episode_ids = set(excluded_episode_ids or ())
    remaining = [ep for ep in episodes if ep["episode_id"] not in excluded_episode_ids]
    pattern_counts = Counter()
    run_counts = Counter()
    while remaining and len(selected) < budget:
        eligible = [ep for ep in remaining if run_counts[ep["run_id"]] == 0]
        if not eligible:
            eligible = remaining
        choice = min(
            eligible,
            key=lambda ep: (
                pattern_counts[ep["vote_pattern"]],
                run_counts[ep["run_id"]],
                ep["vote_pattern"],
                ep["run_id"],
                ep["start_time_s"],
            ),
        )
        selected.append(choice)
        remaining.remove(choice)
        pattern_counts[choice["vote_pattern"]] += 1
        run_counts[choice["run_id"]] += 1
    return selected, len(episodes), episodes


def detector_vote_pattern(row, thresholds=None):
    gates = thresholds or row["thresholds"]
    return sum(row["scores"][model] > gates[model] for model in DETECTOR_FILES)


def summarize_episode(records, episode, fault_candidates, review_thresholds):
    rows = [records[key] for key in episode["keys"]]
    detector_summary = {}
    for detector in DETECTOR_FILES:
        scores = [row["scores"][detector] for row in rows]
        main_threshold = rows[-1]["thresholds"][detector]
        review_threshold = review_thresholds[episode["fold"]][detector]
        detector_summary[detector] = {
            "score_at_decision": scores[-1],
            "main_threshold": main_threshold,
            "review_threshold": review_threshold,
            "max_score_in_segment": max(scores),
            "max_review_threshold_ratio": max(scores) / review_threshold if review_threshold else None,
            "windows_above_main_threshold": sum(score > main_threshold for score in scores),
            "windows_above_review_threshold": sum(score > review_threshold for score in scores),
            "segment_windows": len(scores),
        }
    class_scores = defaultdict(list)
    class_counts = Counter()
    first_choice_counts = Counter()
    for key in episode["candidate_keys"]:
        for rank, candidate in enumerate(fault_candidates.get(key, [])):
            class_id = candidate["fault_type"]
            class_scores[class_id].append(float(candidate["score"]))
            class_counts[class_id] += 1
            if rank == 0:
                first_choice_counts[class_id] += 1
    consensus = [
        {"fault_type": class_id, "top_two_appearances": class_counts[class_id],
         "first_choice_windows": first_choice_counts[class_id],
         "mean_score": sum(scores) / len(scores)}
        for class_id, scores in class_scores.items()
    ]
    consensus.sort(key=lambda item: (-item["first_choice_windows"], -item["mean_score"], item["fault_type"]))
    return {
        "episode_id": episode["episode_id"],
        "start_time_s": episode["start_time_s"],
        "end_time_s": episode["end_time_s"],
        "duration_s": episode["duration_s"],
        "candidate_window_count": episode["candidate_window_count"],
        "segment_window_count": episode["window_count"],
        "peak_review_votes": episode["peak_detector_votes"],
        "peak_main_threshold_votes": episode["peak_baseline_votes"],
        "detector_summary": detector_summary,
        "fault_candidate_consensus": consensus[:6],
    }


def build_case(key, record, history, candidate_map, pca_evidence, raw_runs, channel_names, units,
               sample_rate, review_thresholds=None):
    fold, role, run_id, _start, end = key
    signals, pt417 = raw_runs[run_id]
    current_time = end / sample_rate
    start = max(0, end - 120)
    sample_indices = list(range(start, end + 1, max(1, sample_rate * 5)))
    if not sample_indices or sample_indices[-1] != end:
        sample_indices.append(end)
    signal_points = []
    for index in sample_indices:
        values = signals[index]
        channel_values = {
            name: {"value": float(value), "unit": units[name]}
            for name, value in zip(channel_names, values)
        }
        channel_values["two_inch_line_pressure"] = {
            "value": float(pt417[index]), "unit": "MPa",
        }
        signal_points.append({"time_s": index / sample_rate, "channels": channel_values})

    observations = []
    for old_key, old in history:
        if old_key[2] != run_id or old["window_end_s"] < current_time - 120 or old["window_end_s"] > current_time:
            continue
        obs = {
            "time_s": old["window_end_s"],
            "scores": old["scores"],
            "thresholds": old["thresholds"],
            "review_thresholds": review_thresholds.get(old_key[0], {}) if review_thresholds else {},
        }
        if old_key == key:
            obs.update(pca_evidence.get(key, {}))
            obs["fault_candidates"] = candidate_map.get(key, [])
        observations.append(obs)
    observations.sort(key=lambda row: row["time_s"])
    current_evidence = pca_evidence.get(key, {})
    episode_metadata = record.get("episode_context")
    return {
        "run_id": run_id,
        "fold": fold,
        "role": role,
        "window_end_s": current_time,
        "scores": record["scores"],
        "thresholds": record["thresholds"],
        "review_thresholds": review_thresholds.get(fold, {}) if review_thresholds else {},
        "force_review": bool(review_thresholds and detector_vote_pattern(record, review_thresholds[fold]) > 0),
        "pca_residual_by_channel": current_evidence.get("pca_residual_by_channel", {}),
        "standardized_deviation_by_channel": current_evidence.get("standardized_deviation_by_channel", {}),
        "fault_candidates": candidate_map.get(key, []),
        "episode_context": episode_metadata,
        "channel_units": units,
        "observations": observations,
        "signal_points": signal_points,
        # These are local-only evaluation values. ToolCallingAgent._public_case and
        # every evidence tool project an explicit allowlist that omits them.
        "truth": record["truth"],
        "fault_class": record["fault_class"],
    }


def alarm_starts(rows, prediction_key, clear_windows=2):
    direct_key = "agent_direct_alarm" if prediction_key == "agent_anomaly" else None
    return replay_alarm_starts(rows, prediction_key, clear_windows, direct_alarm_key=direct_key)


class AlarmDiagnosis:
    """One run, one chronological pass. Publish one follow-up per open alarm."""

    def __init__(self, clear_windows=2):
        self.clear_windows = clear_windows
        self.previous_time = None
        self.start = None
        self.positive = self.negative = self.support = 0
        self.candidate = None
        self.reported = False

    def step(self, row, candidate):
        now = row["window_end_s"]
        if self.previous_time is not None and now - self.previous_time != 5:
            self.__init__(self.clear_windows)
        self.previous_time = now
        positive = row["agent_anomaly"]
        self.positive = self.positive + 1 if positive else 0
        self.negative = 0 if positive else self.negative + 1
        if self.negative >= self.clear_windows:
            self.start = None
        if self.start is None and positive and (self.positive >= 2 or row["agent_direct_alarm"]):
            self.start = row["end_index"]
            self.initial_type = row["agent_fault_type"]
            self.support = 0
            self.reported = False
        if self.start is None:
            return None
        if candidate != self.candidate or not positive:
            self.support = 0
        self.candidate = candidate
        if positive and candidate != "待确认":
            self.support += 1
        if self.support >= 3 and not self.reported and self.initial_type in ("待确认", candidate):
            self.reported = True
            return {"alarm_index": self.start, "fault_type": candidate, "time_s": now}
        return None


def diagnosis_summary(rows, events, prediction_key, fault_key, consensus_seconds=0,
                      diagnosis_delay_seconds=0, use_followup=False, alarm_clear_windows=2):
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["run_id"]].append(row)
    details = []
    for run_id, intervals in events.items():
        if run_id not in by_run:
            continue
        alarms = list(alarm_starts(by_run[run_id], prediction_key, alarm_clear_windows))
        for event in intervals:
            alarm = next((row for row in alarms if event["start_index"] <= row["end_index"] < event["end_index_exclusive"]), None)
            diagnosis = alarm.get(fault_key) if alarm else None
            diagnosis_at = alarm
            if alarm and use_followup:
                update = next((r for r in by_run[run_id] if r.get("diagnosis_update")
                               and r["diagnosis_update"]["alarm_index"] == alarm["end_index"]
                               and r["end_index"] < event["end_index_exclusive"]), None)
                if update:
                    diagnosis_at = update
                    diagnosis = update["diagnosis_update"]["fault_type"]
            if alarm and diagnosis_delay_seconds > 0:
                diagnosis_at = next(
                    (row for row in by_run.get(run_id, [])
                     if row["window_end_s"] >= alarm["window_end_s"] + diagnosis_delay_seconds
                     and event["start_index"] <= row["end_index"] < event["end_index_exclusive"]),
                    None,
                )
                diagnosis = diagnosis_at.get(fault_key) if diagnosis_at else None
            if diagnosis_at and consensus_seconds > 0:
                history = [
                    row for row in by_run.get(run_id, [])
                    if diagnosis_at["window_end_s"] - consensus_seconds
                    <= row["window_end_s"] <= diagnosis_at["window_end_s"]
                    and row.get("fault_scores")
                ]
                if history:
                    averaged = {
                        f"F{fault}": sum(row["fault_scores"][f"F{fault}"] for row in history) / len(history)
                        for fault in range(1, 7)
                    }
                    diagnosis = max(averaged, key=averaged.get)
            elif diagnosis_at is not None and not use_followup:
                diagnosis = diagnosis_at.get(fault_key)
            expected = f"F{event['fault_case']}"
            status = "missed" if alarm is None else ("uncertain" if diagnosis not in {f"F{i}" for i in range(1, 7)} else ("correct" if diagnosis == expected else "incorrect"))
            details.append({
                "run_id": run_id, "event_number": event["event_number"], "true_fault": expected,
                "alarm_index": alarm["end_index"] if alarm else None,
                "diagnosis_time_s": diagnosis_at["window_end_s"] if diagnosis_at else None,
                "diagnosis_delay_s": (
                    diagnosis_at["window_end_s"] - alarm["window_end_s"]
                    if diagnosis_at and alarm else None
                ),
                "diagnosis_update_available": bool(
                    alarm and diagnosis_at
                    and diagnosis_at["window_end_s"] >= alarm["window_end_s"] + diagnosis_delay_seconds
                    and (not use_followup or diagnosis_at.get("diagnosis_update") is not None)
                ),
                "diagnosis": diagnosis, "status": status,
            })
    detected = sum(item["status"] != "missed" for item in details)
    correct = sum(item["status"] == "correct" for item in details)
    per_fault = {}
    for fault in range(1, 7):
        matching = [item for item in details if item["true_fault"] == f"F{fault}"]
        per_fault[f"F{fault}"] = {
            "events": len(matching),
            "detected": sum(item["status"] != "missed" for item in matching),
            "correctly_diagnosed": sum(item["status"] == "correct" for item in matching),
            "incorrect_type": sum(item["status"] == "incorrect" for item in matching),
            "missed": sum(item["status"] == "missed" for item in matching),
        }
    return {
        "true_events": len(details), "detected_events": detected,
        "uncertain_events": sum(item["status"] == "uncertain" for item in details),
        "incorrect_events": sum(item["status"] == "incorrect" for item in details),
        "correctly_diagnosed_events": correct,
        "event_detection_recall": detected / len(details) if details else None,
        "end_to_end_diagnosis_rate": correct / len(details) if details else None,
        "per_fault_type": per_fault,
        "diagnosis_smoothing_seconds": consensus_seconds,
        "diagnosis_update_delay_seconds": diagnosis_delay_seconds,
        "details": details,
    }


def evaluation_event_inventory(events_path, splits_path):
    with Path(splits_path).open(encoding="utf-8") as stream:
        folds = json.load(stream)["folds"]
    events = list(csv_rows(Path(events_path)))
    event_ids = {(row["run_id"], int(row["event_number"])) for row in events}
    held_out_by_fold = {}
    held_out_counts = Counter()
    for fold, roles in folds.items():
        held_out_runs = set(roles["fault_test"])
        held_out = [
            (row["run_id"], int(row["event_number"]))
            for row in events if row["run_id"] in held_out_runs
        ]
        held_out_by_fold[fold] = {
            "fault_test_runs": len(held_out_runs),
            "annotated_events": len(held_out),
        }
        held_out_counts.update(held_out)
    if set(held_out_counts) != event_ids or any(count != 1 for count in held_out_counts.values()):
        raise ValueError("Each annotated fault event must be held out exactly once across the outer folds")
    return {
        "annotation_source": str(events_path),
        "annotated_events_total": len(event_ids),
        "unique_fault_runs_total": len({run_id for run_id, _ in event_ids}),
        "outer_test_protocol": "run-separated three-fold cross-validation; each annotated event is tested once",
        "held_out_by_fold": held_out_by_fold,
        "independent_event_count": len(event_ids),
        "note": "Overlapping windows inside one event are correlated samples, not additional independent events.",
    }


def apply_episode_results(rows, episode_results):
    """Attach a segment review only at the actual API decision time."""
    for row in rows:
        episode_id = row.get("episode_id")
        if not row.get("episode_api_selected") or episode_id not in episode_results:
            row.setdefault("agent_fault_type", row.get("agent_result", {}).get("fault_type", "待确认"))
            continue
        result = episode_results[episode_id]
        if row.get("api_episode_representative"):
            row["agent_anomaly"] = result["decision"] == "异常确认"
            row["agent_fault_type"] = result.get("fault_type", "待确认")
            row["agent_result"] = result
        else:
            row["agent_fault_type"] = row["agent_result"].get("fault_type", row.get("fixed_fault_type", "待确认"))
            row["agent_result"]["episode_review_id"] = episode_id
            row["agent_result"]["episode_review_at_s"] = result["decision_time"]
            row["agent_result"]["episode_review_decision"] = result["decision"]
    return rows


def episode_subset_metrics(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row.get("episode_api_selected"):
            grouped[row["episode_id"]].append(row)
    evaluated = []
    for episode_id, episode_rows in grouped.items():
        ordered = sorted(episode_rows, key=lambda row: row["end_index"])
        representative = next((row for row in ordered if row.get("api_episode_representative")), None)
        if representative is None:
            continue
        truth = representative["truth"]
        if truth == -1:
            continue
        prior = [row for row in ordered if row["end_index"] <= representative["end_index"]]
        consecutive_rule_alarm = len(prior) >= 2 and all(
            row["fixed_anomaly"] for row in prior[-2:]
        ) and prior[-1]["end_index"] - prior[-2]["end_index"] == 5
        evaluated.append({
            "episode_id": episode_id,
            "truth": truth,
            "fixed_anomaly": consecutive_rule_alarm,
            "agent_anomaly": representative["agent_anomaly"],
        })
    def metrics(key):
        tp = sum(item["truth"] == 1 and item[key] for item in evaluated)
        fp = sum(item["truth"] == 0 and item[key] for item in evaluated)
        fn = sum(item["truth"] == 1 and not item[key] for item in evaluated)
        tn = sum(item["truth"] == 0 and not item[key] for item in evaluated)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {
            "n": len(evaluated), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }
    return {
        "submitted_episodes": len(grouped),
        "evaluated_episodes": len(evaluated),
        "ignored_mixed_or_recovery_episodes": len(grouped) - len(evaluated),
        "decision_changes_vs_fixed_rule": sum(
            item["fixed_anomaly"] != item["agent_anomaly"] for item in evaluated
        ),
        "fixed_rule": metrics("fixed_anomaly"),
        "agent": metrics("agent_anomaly"),
    }


def archive_previous_run(output_dir):
    files = [output_dir / name for name in ("summary.json", "windows.jsonl", "event_diagnoses.json")]
    files = [path for path in files if path.is_file()]
    if not files:
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = output_dir / "history" / timestamp
    destination.mkdir(parents=True, exist_ok=False)
    for path in files:
        path.rename(destination / path.name)
    return str(destination)


def reviewed_episode_ids_from_logs(paths, prompt_version=None, local_policy=None, review_quantile=None):
    """Only successful LLM-backed decisions count as already reviewed."""
    reviewed = set()
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                result = row.get("agent_result", {})
                if prompt_version is not None and result.get("prompt_version") != prompt_version:
                    continue
                if local_policy is not None and row.get("local_policy") != local_policy:
                    continue
                if review_quantile is not None and row.get("review_quantile") != review_quantile:
                    continue
                if row.get("api_episode_representative") and result.get("fallback_reason") is None and result.get("model"):
                    episode_id = row.get("episode_id")
                    if episode_id:
                        reviewed.add(episode_id)
    return reviewed


def review_signature(config, key, case):
    # Parallel tree reductions and PCA batch sizes can change the last few bits.
    def canonical(value):
        if isinstance(value, float):
            return round(value, 10)
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [canonical(v) for v in value]
        return value

    inputs = {k: v for k, v in case.items() if k not in ("truth", "fault_class")}
    payload = json.dumps([config, key, canonical(inputs)], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def prepared_replay_metrics(rows, alarm_clear_windows, sample_rate):
    events = load_annotations(PREPARED_DIR / "events.csv")
    normal_samples = {
        row["run_id"]: int(row["normal_samples"])
        for row in csv_rows(PREPARED_DIR / "runs.csv")
    }
    evaluation = {
        "stride_s": 5.0, "alarm_clear_windows": alarm_clear_windows,
        "annotations": events, "normal_samples": normal_samples, "sample_rate_hz": sample_rate,
    }
    local_rows = [
        {**row, "agent_direct_alarm": False, "agent_anomaly": row["local_expert_anomaly"]}
        for row in rows
    ]

    def diagnosis(prediction_key, fault_key, **options):
        return diagnosis_summary(
            rows, events, prediction_key, fault_key,
            alarm_clear_windows=alarm_clear_windows, **options,
        )

    return {
        "event_evaluation": {
            "source": "prepared/events.csv and prepared/runs.csv",
            "interval_convention": "[start_index, end_index_exclusive)",
            "normal_exposure": "normal sample counts for all replayed runs",
        },
        "metrics": evaluate(rows, **evaluation),
        "local_expert_metrics": evaluate(local_rows, **evaluation),
        "event_diagnosis": {
            "agent_with_followup": diagnosis("agent_anomaly", "agent_fault_type", use_followup=True),
            "fixed_rule": diagnosis("fixed_anomaly", "fixed_fault_type"),
            "local_expert": diagnosis("local_expert_anomaly", "local_expert_fault_type"),
            "local_expert_diagnosis_smoothing": {
                str(seconds): diagnosis("local_expert_anomaly", "local_expert_fault_type",
                                        consensus_seconds=seconds)
                for seconds in (15, 30, 60, 120)
            },
            "local_expert_delayed_diagnosis": {
                str(seconds): diagnosis(
                    "local_expert_anomaly", "local_expert_fault_type",
                    consensus_seconds=30, diagnosis_delay_seconds=seconds,
                )
                for seconds in (30, 60, 120, 240)
            },
            "agent": diagnosis("agent_anomaly", "agent_fault_type"),
        },
    }


def write_replay_summary(output_dir, summary):
    event_path = output_dir / "event_diagnoses.json"
    event_path.write_text(json.dumps(summary["event_diagnosis"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def saved_alarm_policy(summary, rows):
    policy = summary.get("alarm_policy")
    if policy is not None:
        return policy, "recorded"

    # The original v8 exporter used two windows but did not save the alarm policy.
    policy = {
        "positive_windows_to_open": 2, "negative_windows_to_clear": 2,
        "window_stride_seconds": 5,
    }
    historical = summary.get("metrics", {}).get("event", {})
    reproduced = evaluate(rows)["event"]
    fields = ("alarm_events", "matched_events", "false_alarm_events", "median_detection_delay_s")
    if any(
        field not in historical.get(branch, {}) or historical[branch][field] != metrics[field]
        for branch, metrics in reproduced.items() for field in fields
    ):
        raise ValueError("Legacy summary has no alarm_policy and its saved metrics do not match the two-window v8 defaults")
    return policy, "legacy_v8_default_verified"


def replay_saved_log(log_path, output_dir):
    """Re-evaluate a completed replay at its recorded alarm settings without API access."""
    if output_dir.resolve() == log_path.parent.resolve():
        raise ValueError("Use a separate --output-dir for saved-log evaluation")
    with (log_path.parent / "summary.json").open(encoding="utf-8-sig") as stream:
        original = json.load(stream)
    records = load_detector_rows()
    rows = []
    with log_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            saved = json.loads(line)
            key = key_from_row(saved)
            record = records.pop(key, None)
            if record is None:
                raise ValueError(f"Saved log has an extra or duplicate window: {key}")
            if any(saved[field] != record[field] for field in ("window_end_s", "scores", "thresholds")):
                raise ValueError(f"Saved log does not match current detector scores and thresholds: {key}")
            # Ground truth comes from the current prepared exports, including for shared logs.
            saved["truth"] = record["truth"]
            saved["fault_class"] = record["fault_class"]
            rows.append(saved)
    if records or len(rows) != original["n_windows"]:
        raise ValueError("Saved log is incomplete or does not match the current detector windows")

    policy, policy_source = saved_alarm_policy(original, rows)
    clear_windows = int(policy["negative_windows_to_clear"])
    with (PREPARED_DIR / "splits.json").open(encoding="utf-8") as stream:
        sample_rate = json.load(stream)["sample_rate_hz"]
    # Preserve run metadata separately so historical API usage is not charged to this command.
    summary = {
        "cached_replay": {
            "source_log": str(log_path), "new_api_requests": 0,
            "alarm_policy_source": policy_source,
            "source_api_usage": original.get("token_usage"),
            "source_successful_api_episodes": original.get("api_episodes_successful_in_metrics"),
        },
        "n_windows": len(rows), "alarm_policy": policy,
        **prepared_replay_metrics(rows, clear_windows, sample_rate),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_replay_summary(output_dir, summary)
    return summary


def run_replay(*, feature_set="stats", offline=False, api_window_budget=0, review_quantile=0.95,
               allow_version_mismatch=False, exclude_reviewed_log=None, all_unreviewed=False,
               output_dir=OUTPUT_DIR, local_policy="balanced", enable_auxiliary_f6=False,
               use_pressure_gate=True, alarm_clear_windows=2, llm_min_review_votes=1):
    if local_policy not in ("balanced", "calibrated", "recall"):
        raise ValueError("Unknown local policy")
    if feature_set != "stats":
        raise ValueError("Agent replay is aligned to the team's main stats experiment only")
    if (api_window_budget or all_unreviewed) and not (os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")):
        raise ValueError("Set DEEPSEEK_API_KEY before using a nonzero --api-window-budget")
    runtime_sklearn_version = validate_runtime_version(allow_version_mismatch)
    records = load_detector_rows()
    candidate_map = load_fault_candidates()
    state_scores = score_operating_states(FEATURES_DIR, PREPARED_DIR / "splits.json")
    if state_scores.keys() != records.keys():
        raise ValueError("Operating-state predictions do not align with the detector windows")
    channel_names, units = load_channel_metadata()
    review_thresholds, review_threshold_metadata = load_review_thresholds(review_quantile)
    agent = ToolCallingAgent()
    review_config = [PROMPT_VERSION, local_policy, review_quantile, enable_auxiliary_f6, use_pressure_gate,
                     agent.model, agent.base_url, agent.max_tool_calls]
    # Invalidate a cached decision after changes to the coordinator or evidence contract.
    for name in ("agent.py", "tools.py"):
        review_config.append(hashlib.sha256((PROJECT_DIR / "cranfield_agent" / name).read_bytes()).hexdigest())
    cache = {}
    excluded_ids = set()
    if exclude_reviewed_log:
        excluded_ids |= reviewed_episode_ids_from_logs([exclude_reviewed_log])
    if all_unreviewed:
        prior_logs = sorted((output_dir / "history").glob("*/windows.jsonl")) + [output_dir / "windows.jsonl"]
        for path in prior_logs:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.endswith("\n"):  # interrupted final write
                        continue
                    saved = json.loads(line)
                    signature = saved.get("review_signature")
                    if signature and saved["agent_result"].get("fallback_reason") is None:
                        cache[signature] = saved["agent_result"]
        api_window_budget = len(candidate_episodes(records, review_thresholds=review_thresholds))
    selected_episodes, episode_count, episodes = select_candidate_budget(
        records, 0 if offline else api_window_budget, review_thresholds, excluded_ids
    )
    representative_to_episode = {
        episode["representative_key"]: episode for episode in selected_episodes
    }
    key_to_episode = {
        key: episode for episode in episodes for key in episode["keys"]
    }
    selected_representatives = set(representative_to_episode)
    selected_episode_ids = {episode["episode_id"] for episode in selected_episodes}
    baseline_candidate_count = sum(
        detector_vote_pattern(record) > 0 for record in records.values()
    )
    review_candidate_count = sum(
        detector_vote_pattern(record, review_thresholds[key[0]]) > 0
        for key, record in records.items()
    )
    labeled = [record for record in records.values() if record["truth"] in (0, 1)]
    baseline_episode_count = len(candidate_episodes(records))
    review_candidates = [
        record for key, record in records.items()
        if detector_vote_pattern(record, review_thresholds[key[0]]) > 0
    ]
    review_true_hits = sum(record["truth"] == 1 for record in review_candidates)
    labeled_anomalies = sum(record["truth"] == 1 for record in labeled)
    review_normal_hits = sum(record["truth"] == 0 for record in review_candidates)
    baseline_candidates = [
        record for record in records.values() if detector_vote_pattern(record) > 0
    ]
    baseline_true_hits = sum(record["truth"] == 1 for record in baseline_candidates)
    baseline_normal_hits = sum(record["truth"] == 0 for record in baseline_candidates)
    pca_evidence = load_selected_pca_evidence(records, selected_representatives, channel_names)
    raw_runs = load_raw_runs({episode["run_id"] for episode in selected_episodes})
    auxiliary_references = load_auxiliary_pressure_references()
    with (PREPARED_DIR / "splits.json").open(encoding="utf-8") as stream:
        sample_rate = json.load(stream)["sample_rate_hz"]
    ordered = sorted(records.items(), key=lambda item: (item[0][2], item[1]["window_end_s"]))
    by_run = defaultdict(list)
    for key, record in ordered:
        by_run[key[2]].append((key, record))

    output_dir.mkdir(parents=True, exist_ok=True)
    archived_run = archive_previous_run(output_dir)
    log_path = output_dir / "windows.jsonl"
    compact = []
    attempts = successful = reused = 0
    tool_call_count = 0
    token_totals = Counter()
    model_versions_seen = Counter()
    with log_path.open("w", encoding="utf-8") as log:
        for run_id in sorted(by_run):
            history = by_run[run_id]
            tracker = AlarmDiagnosis(alarm_clear_windows)
            support_streak = 0
            f6_support_streak = 0
            high_pressure_windows = 0
            for index, (key, record) in enumerate(history):
                baseline = fixed_rule({**record, "window_end_s": record["window_end_s"], "run_id": run_id, "fault_candidates": candidate_map.get(key, [])})
                state = state_scores[key]
                if index and record["window_end_s"] - history[index - 1][1]["window_end_s"] != 5:
                    support_streak = 0
                    f6_support_streak = 0
                    high_pressure_windows = 0
                threshold = state["normal_threshold"] if local_policy == "calibrated" else 0.5
                vote_thresholds = review_thresholds[key[0]] if local_policy == "recall" else None
                persistence_windows = 3 if local_policy == "recall" else 6
                if local_policy == "recall":
                    threshold = 0.65
                supported = (
                    state["normal_score"] < threshold
                    and detector_vote_pattern(record, vote_thresholds) > 0
                )
                support_streak = support_streak + 1 if supported else 0
                f6_supported = (
                    state["f6_score"] >= state["f6_threshold"]
                    and state["pt417_mean"] > state["pt417_threshold"]
                )
                f6_support_streak = f6_support_streak + 1 if f6_supported else 0
                pressure_gate = state["pt417_f6_gate"]
                above_gate = pressure_gate is not None and state["pt417_mean"] > pressure_gate
                high_pressure_windows = high_pressure_windows + 1 if above_gate else 0
                pressure_alarm = use_pressure_gate and high_pressure_windows >= 6
                auxiliary_f6_alarm = pressure_alarm or (enable_auxiliary_f6 and f6_support_streak >= 6)
                local_anomaly = (
                    baseline["decision"] == "异常确认"
                    or support_streak >= persistence_windows
                    or auxiliary_f6_alarm
                )
                local_fault = "F6" if auxiliary_f6_alarm else state["top_fault"]
                if local_fault == "F6" and not pressure_alarm and f6_support_streak < 6:
                    local_fault = "待确认"
                local = {**baseline, "decision": "异常确认" if local_anomaly else "驳回",
                         "fault_type": local_fault if local_anomaly else "待确认",
                         "reason": f"复核门槛下检测器票数 {detector_vote_pattern(record, vote_thresholds)}；正常类得分 {state['normal_score']:.3f}、策略阈值 {threshold:.3f}；PT417窗口均值 {state['pt417_mean']:.4f} MPa、normal_fit 99%参考 {state['pt417_threshold']:.4f} MPa；F6分类分数 {state['f6_score']:.3f}、normal_calibration 99%阈值 {state['f6_threshold']:.3f}、连续支持 {f6_support_streak} 窗。"}
                episode = key_to_episode.get(key)
                if pressure_alarm:
                    local["reason"] += f" PT417 超过折内 F6 分界值 {pressure_gate:.4f} MPa 已持续 {high_pressure_windows} 窗。"
                representative_episode = representative_to_episode.get(key)
                signature = None
                cached = False
                review_suppressed = False
                if representative_episode:
                    episode = representative_episode
                    case = build_case(key, record, history, candidate_map, pca_evidence, raw_runs,
                                      channel_names, units, sample_rate, review_thresholds)
                    case["auxiliary_pressure_reference"] = auxiliary_references[key[0]]
                    case["operating_state"] = {**state, "active_normal_threshold": threshold,
                                               "persistent_f6_support": pressure_alarm or f6_support_streak >= 6}
                    case["local_assessment"] = {"decision": local["decision"], "fault_type": local["fault_type"],
                                                "reason": local["reason"],
                                                "auxiliary_f6_alarm": auxiliary_f6_alarm}
                    # Review at the first candidate. The eventual length and peak are unknown.
                    prefix = {**episode, "keys": [key], "candidate_keys": [key],
                              "window_count": 1, "candidate_window_count": 1, "duration_s": 0,
                              "end_time_s": record["window_end_s"],
                              "peak_detector_votes": detector_vote_pattern(record, review_thresholds[key[0]]),
                              "peak_baseline_votes": detector_vote_pattern(record)}
                    case["episode"] = summarize_episode(records, prefix, candidate_map, review_thresholds)
                    signature = review_signature(review_config, key, case)
                    cached = signature in cache
                    result = dict(cache[signature]) if cached else agent.run(case)
                    review_decision = (result["review_decision"] if cached else
                                       result["decision"] if result["fallback_reason"] is None else None)
                    review_fault_type = result.get("review_fault_type", result.get("fault_type"))
                    if cached and result.get("review_suppressed_by_vote_gate"):
                        result["decision"] = "异常确认"
                        result["fault_type"] = review_fault_type
                    if result["fallback_reason"] is not None:
                        result.update(local)
                    elif review_decision == "证据不足" and not cached:
                        result["review_reason"] = result["reason"]
                        result["decision"] = local["decision"]
                        result["fault_type"] = local["fault_type"]
                        result["reason"] = "模型复核证据不足，采用本地判断。" + local["reason"]
                    if (result["fallback_reason"] is None
                            and review_decision == "异常确认"
                            and not local_anomaly
                            and detector_vote_pattern(record, review_thresholds[key[0]]) < llm_min_review_votes):
                        result["review_reason"] = result["reason"]
                        result["decision"] = local["decision"]
                        result["fault_type"] = local["fault_type"]
                        result["reason"] = (
                            f"模型确认被复核门槛拦截：当前 {detector_vote_pattern(record, review_thresholds[key[0]])} "
                            f"票，要求至少 {llm_min_review_votes} 票。采用本地判断。" + local["reason"]
                        )
                        review_suppressed = True
                    result["review_fault_type"] = review_fault_type
                    result["review_suppressed_by_vote_gate"] = review_suppressed
                    result["review_decision"] = review_decision
                    reused += int(cached)
                    attempts += int(not cached)
                    successful += int(not cached and result["fallback_reason"] is None)
                    tool_call_count += 0 if cached else len(result["tool_calls"])
                    response_trace = result.get("agent_response") or {}
                    usage = {} if cached else (response_trace.get("usage") or {})
                    for metric in ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "requests"):
                        token_totals[metric] += int(usage.get(metric, 0) or 0)
                    if not cached:
                        model_versions_seen.update(response_trace.get("api_models_seen", []))
                else:
                    result = local.copy()
                    result.update({
                        "model": None, "prompt_version": None, "agent_response": None,
                        "tool_calls": [],
                        "fallback_reason": None,
                        "elapsed_ms": 0.0,
                    })
                episode_selected = bool(episode and episode["episode_id"] in selected_episode_ids)
                row = {
                    "fold": key[0], "role": key[1], "run_id": run_id,
                    "start_index": key[3], "end_index": key[4], "window_end_s": record["window_end_s"],
                    "truth": record["truth"], "fault_class": record["fault_class"],
                    "scores": record["scores"], "thresholds": record["thresholds"],
                    "detector_vote_count": detector_vote_pattern(record, review_thresholds[key[0]]),
                    "baseline_vote_count": detector_vote_pattern(record),
                    "fixed_anomaly": baseline["decision"] == "异常确认",
                    "agent_anomaly": result["decision"] == "异常确认",
                    "fixed_fault_type": baseline["fault_type"],
                    "local_expert_anomaly": local_anomaly,
                    "local_expert_fault_type": local["fault_type"],
                    "episode_id": episode["episode_id"] if episode else None,
                    "candidate_episode": episode is not None,
                    "episode_api_selected": episode_selected,
                    "api_selected": key in selected_representatives,
                    "review_signature": signature,
                    "review_reused": cached,
                    "review_suppressed_by_vote_gate": review_suppressed,
                    "local_policy": local_policy,
                    "review_quantile": review_quantile,
                    "api_episode_representative": key in selected_representatives,
                    "agent_direct_alarm": bool(
                        key in selected_representatives and result.get("review_decision") == "异常确认"
                        and not review_suppressed and result.get("fallback_reason") is None
                    ),
                    "agent_result": result,
                    "agent_fault_type": result["fault_type"],
                    "pressure_gate_alarm": pressure_alarm,
                    "fault_scores": state["fault_scores"],
                }
                followup_type = row["agent_fault_type"]
                if (row["agent_anomaly"] and f6_support_streak >= 6
                        and (state["top_fault"] == "F6" or any(
                            c["fault_type"] == "F6" for c in candidate_map.get(key, [])[:1]))):
                    followup_type = "F6"
                elif followup_type == "F6" and not pressure_alarm:
                    followup_type = "待确认"
                row["diagnosis_update"] = tracker.step(row, followup_type)
                compact.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                if representative_episode:
                    log.flush()
    submitted = [row for row in compact if row["episode_api_selected"]]
    evaluated_submitted = [row for row in submitted if row["truth"] in (0, 1)]
    subset_metrics = evaluate(evaluated_submitted, stride_s=5.0,
                              alarm_clear_windows=alarm_clear_windows)["window"]
    subset_evaluation = {
        "submitted_windows": len(submitted),
        "evaluated_labeled_windows": len(evaluated_submitted),
        "decision_changes_vs_fixed_rule": sum(row["fixed_anomaly"] != row["agent_anomaly"] for row in submitted),
        "fixed_rule_window_metrics": subset_metrics["fixed_rule"],
        "agent_window_metrics": subset_metrics["agent"],
    }
    reviewed = [r for r in compact if r["api_selected"] and r["truth"] in (0, 1)]
    summary = {
        "paired_api_review": {
            "labeled_attempts": len(reviewed),
            "fallbacks": sum(r["agent_result"]["fallback_reason"] is not None for r in reviewed),
            "repair_attempted": sum(r["agent_result"].get("repair_attempted", False) for r in reviewed),
            "repair_succeeded": sum(r["agent_result"].get("repair_succeeded", False) for r in reviewed),
            "abstentions": sum(r["agent_result"].get("review_decision") == "证据不足" for r in reviewed),
            "corrected_local_detection": sum(r["agent_anomaly"] == r["truth"] != r["local_expert_anomaly"] for r in reviewed),
            "introduced_detection_error": sum(r["agent_anomaly"] != r["truth"] == r["local_expert_anomaly"] for r in reviewed),
        },
        "previous_run_archive": archived_run,
        "excluded_previously_reviewed_episode_ids": sorted(excluded_ids),
        "evaluation_scope_note": "Repeatedly inspected episodes are development cases. Excluding them avoids retesting identical segments, but does not establish independent runs or an untouched final test set.",
        "event_test_inventory": evaluation_event_inventory(
            PREPARED_DIR / "events.csv", PREPARED_DIR / "splits.json"
        ),
        "feature_set": feature_set,
        "alarm_policy": {
            "positive_windows_to_open": 2,
            "negative_windows_to_clear": alarm_clear_windows,
            "window_stride_seconds": 5,
        },
        "llm_override_policy": {
            "minimum_review_votes": llm_min_review_votes,
            "suppressed_direct_confirmations": sum(row["review_suppressed_by_vote_gate"] for row in compact),
            "note": "The direct LLM confirmation is applied only when local evidence already raises an alarm or review votes meet this threshold.",
        },
        "local_expert": {
            "model": "ExtraTreesClassifier",
            "classes": ["normal", "F1", "F2", "F3", "F4", "F5", "F6"],
            "auxiliary_model": "PT417-only ExtraTrees binary F6 classifier, calibrated on normal_calibration",
            "pt417_precondition": "window mean above fold normal_fit 99th percentile",
            "training_roles": ["normal_fit", "fault_fit"],
            "policy": local_policy,
            "auxiliary_f6_enabled": enable_auxiliary_f6,
            "pressure_gate_enabled": use_pressure_gate,
            "pressure_gates_mpa": {fold: next(s["pt417_f6_gate"] for k, s in state_scores.items() if k[0] == fold)
                                   for fold in review_thresholds},
            "threshold_source": (
                "normal_calibration normal-class score" if local_policy == "calibrated"
                else "fixed 0.65" if local_policy == "recall" else "fixed 0.5"
            ),
            "threshold_quantile": 0.01 if local_policy == "calibrated" else None,
            "threshold_selection_note": (
                "Recall policy is an exploratory development candidate selected on repeatedly inspected runs. "
                "It requires independent run-level validation before performance claims."
                if local_policy == "recall" else None
            ),
            "f6_auxiliary_threshold_source": "99th percentile of F6 probability on normal_calibration",
            "supplementary_alarm_policy": (
                "recall: normal score below 0.65, at least one agent review-gate vote, three consecutive windows; "
                "balanced/calibrated: at least one primary-threshold vote, six consecutive windows"
            ),
            "thresholds_by_fold": {
                fold: next(state["normal_threshold"] for key, state in state_scores.items() if key[0] == fold) if local_policy == "calibrated" else (0.65 if local_policy == "recall" else 0.5)
                for fold in sorted({key[0] for key in state_scores})
            },
        },
        "n_windows": len(compact),
        "candidate_windows": review_candidate_count,
        "candidate_episodes": episode_count,
        "baseline_candidate_windows": baseline_candidate_count,
        "baseline_candidate_episodes": baseline_episode_count,
        "review_gate": review_threshold_metadata,
        "artifact_environment": {
            "runtime_scikit_learn": runtime_sklearn_version,
            "expected_scikit_learn": MODEL_SKLEARN_VERSION,
            "version_mismatch_override": allow_version_mismatch,
            "serialized_estimator_versions": review_threshold_metadata["model_version_warnings"],
            "score_and_threshold_reproduction": "passed",
        },
        "review_gate_anomaly_coverage": {
            "eligible_anomaly_windows": labeled_anomalies,
            "baseline_q99_candidate_anomaly_windows": baseline_true_hits,
            "baseline_q99_candidate_normal_windows": baseline_normal_hits,
            "baseline_q99_anomaly_recall_ceiling": baseline_true_hits / labeled_anomalies if labeled_anomalies else None,
            "candidate_anomaly_windows": review_true_hits,
            "candidate_normal_windows": review_normal_hits,
            "anomaly_recall_ceiling": review_true_hits / labeled_anomalies if labeled_anomalies else None,
            "baseline_q99_candidate_precision": baseline_true_hits / (baseline_true_hits + baseline_normal_hits) if baseline_true_hits + baseline_normal_hits else None,
            "review_candidate_precision": review_true_hits / (review_true_hits + review_normal_hits) if review_true_hits + review_normal_hits else None,
            "anomalies_without_any_review_score": labeled_anomalies - review_true_hits,
        },
        "api_window_budget": 0 if offline else api_window_budget,
        "api_episode_budget": 0 if offline else api_window_budget,
        "api_windows_attempted": attempts,
        "api_windows_without_fallback": successful,
        "api_episodes_attempted": attempts,
        "api_episodes_successful": successful,
        "api_episodes_reused": reused,
        "api_episodes_successful_in_metrics": reused + successful,
        "candidate_api_coverage": (reused + successful) / episode_count if episode_count else None,
        "candidate_vote_pattern": {
            str(vote_count): sum(episode["vote_pattern"] == vote_count for episode in episodes)
            for vote_count in (1, 2, 3)
        },
        "submitted_vote_pattern": {
            str(vote_count): sum(
                episode["vote_pattern"] == vote_count for episode in selected_episodes
            )
            for vote_count in (1, 2, 3)
        },
        "tool_calls_logged": tool_call_count,
        "api_requests_logged": token_totals["requests"],
        "token_usage": {
            "prompt_tokens": token_totals["prompt_tokens"],
            "completion_tokens": token_totals["completion_tokens"],
            "total_tokens": token_totals["total_tokens"],
            "cached_prompt_tokens": token_totals["cached_tokens"],
            "provider_models_seen": dict(model_versions_seen),
            "note": "Aggregated from each request when returned by the provider; costs depend on model and cache pricing.",
        },
        "budgeted_subset_evaluation": subset_evaluation,
        "episode_subset_evaluation": episode_subset_metrics(compact),
        "api_mode": not offline and attempts + reused > 0,
        **prepared_replay_metrics(compact, alarm_clear_windows, sample_rate),
        "windows_log": str(log_path),
    }
    # Rewrite event-level diagnosis log alongside the summary for the report.
    write_replay_summary(output_dir, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-set", choices=("stats",), default="stats")
    parser.add_argument("--local-policy", choices=("balanced", "calibrated", "recall"), default="balanced")
    parser.add_argument("--enable-auxiliary-f6", action="store_true",
                        help="Enable the PT417-only F6 supplementary alarm (experimental)")
    parser.add_argument("--offline", action="store_true", help="Compare the local operating-state expert with the two-vote baseline without API calls")
    parser.add_argument("--disable-pressure-gate", action="store_true",
                        help="Ablation: disable the fold-trained PT417 supplementary alarm")
    parser.add_argument("--alarm-clear-windows", type=int, choices=(2, 4, 6, 12, 18, 24, 36),
                        help="Consecutive negative windows required to close an alert (default 2)")
    parser.add_argument("--llm-min-review-votes", type=int, choices=(1, 2, 3), default=1,
                        help="Minimum detector review votes for a direct LLM alarm when local policy is negative")
    parser.add_argument("--api-episode-budget", "--api-window-budget", dest="api_episode_budget", type=int, default=0,
                        help="Maximum number of candidate episodes sent to the LLM (one API decision per episode); 0 is offline")
    parser.add_argument("--review-quantile", type=float, default=0.95,
                        help="Agent-only review gate quantile from normal calibration data (0.90-0.99)")
    parser.add_argument("--allow-version-mismatch", action="store_true",
                        help="Run saved estimators under a different scikit-learn version (diagnostic only; not for final metrics)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--exclude-reviewed-log", type=Path,
                        help="Exclude API-reviewed episode IDs in a previous windows.jsonl; read before archiving outputs")
    parser.add_argument("--all-unreviewed", action="store_true",
                        help="Call the LLM once for every candidate episode not successfully reviewed in current/history logs")
    parser.add_argument("--replay-log", type=Path,
                        help="Recompute metrics from a completed windows.jsonl and its adjacent summary.json; no API")
    args = parser.parse_args()
    if args.api_episode_budget < 0:
        parser.error("--api-episode-budget must be non-negative")
    if args.offline and args.api_episode_budget:
        parser.error("--offline and a nonzero --api-episode-budget cannot be combined")
    if args.offline and args.all_unreviewed:
        parser.error("--offline and --all-unreviewed cannot be combined")
    if args.all_unreviewed and args.api_episode_budget:
        parser.error("--all-unreviewed cannot be combined with an explicit --api-episode-budget")
    if args.replay_log and (args.offline or args.api_episode_budget or args.all_unreviewed
                            or args.exclude_reviewed_log or args.alarm_clear_windows is not None
                            or args.local_policy != "balanced" or args.review_quantile != 0.95
                            or args.enable_auxiliary_f6 or args.disable_pressure_gate
                            or args.llm_min_review_votes != 1):
        parser.error("--replay-log uses the recorded choices and cannot change review or alarm settings")
    if not 0.90 <= args.review_quantile < 0.99:
        parser.error("--review-quantile must be in [0.90, 0.99)")
    try:
        if args.replay_log:
            target = args.output_dir if args.output_dir != OUTPUT_DIR else OUTPUT_DIR.parent / "cached"
            summary = replay_saved_log(args.replay_log, target)
        else:
            summary = run_replay(
                feature_set=args.feature_set, offline=args.offline,
                api_window_budget=args.api_episode_budget, review_quantile=args.review_quantile,
                allow_version_mismatch=args.allow_version_mismatch,
                exclude_reviewed_log=args.exclude_reviewed_log, all_unreviewed=args.all_unreviewed,
                local_policy=args.local_policy, enable_auxiliary_f6=args.enable_auxiliary_f6,
                use_pressure_gate=not args.disable_pressure_gate,
                alarm_clear_windows=args.alarm_clear_windows or 2,
                llm_min_review_votes=args.llm_min_review_votes, output_dir=args.output_dir,
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(status=1, message=f"Agent replay failed: {error}\n")
    print(json.dumps({key: value for key, value in summary.items() if key not in ("metrics", "event_diagnosis")}, ensure_ascii=False, indent=2))
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
