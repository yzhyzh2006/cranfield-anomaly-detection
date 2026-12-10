"""Chronological JSONL replay and rule-vs-agent comparison."""

from __future__ import annotations

import argparse
import csv
import json
from math import inf, nextafter
from statistics import median
from collections import defaultdict
from pathlib import Path
from typing import Any

from .agent import ToolCallingAgent, fixed_rule


def _window_metrics(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    evaluated = [r for r in rows if r.get("truth") in (0, 1)]
    tp = sum(bool(r[prediction_key]) and r["truth"] == 1 for r in evaluated)
    fp = sum(bool(r[prediction_key]) and r["truth"] == 0 for r in evaluated)
    fn = sum(not bool(r[prediction_key]) and r["truth"] == 1 for r in evaluated)
    tn = sum(not bool(r[prediction_key]) and r["truth"] == 0 for r in evaluated)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(evaluated),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(evaluated) if evaluated else None,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


def load_annotations(path):
    events = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            event = {key: int(row[key]) for key in (
                "fault_case", "event_number", "start_index", "end_index_exclusive",
            )}
            event["recovery_end_index_exclusive"] = int(
                row.get("recovery_end_index_exclusive") or event["end_index_exclusive"]
            )
            events[row["run_id"]].append(event)
    for run_id, intervals in events.items():
        intervals.sort(key=lambda event: event["start_index"])
        previous_end = 0
        for event in intervals:
            start = event["start_index"]
            end = event["end_index_exclusive"]
            recovery = event["recovery_end_index_exclusive"]
            if not previous_end <= start < end <= recovery:
                raise ValueError(f"{run_id}: invalid or overlapping annotated intervals")
            previous_end = recovery
    return events


def alarm_starts(rows, prediction_key, clear_windows=2, *, stride_s=5.0, direct_alarm_key=None):
    def time_of(row):
        return float(row["window_end_s"] if "window_end_s" in row else row["end_index"])

    active = False
    positive_streak = negative_streak = 0
    previous_time = None
    for row in sorted(rows, key=time_of):
        positive = bool(row[prediction_key])
        time_s = time_of(row)
        if previous_time is not None and time_s - previous_time != stride_s:
            active = False
            positive_streak = negative_streak = 0
        previous_time = time_s
        if direct_alarm_key and row.get(direct_alarm_key) and not active:
            active = True
            yield row
            positive_streak = negative_streak = 0
            continue
        if not active:
            positive_streak = positive_streak + 1 if positive else 0
            if positive_streak >= 2:
                active = True
                yield row
                negative_streak = 0
        else:
            negative_streak = negative_streak + 1 if not positive else 0
            if negative_streak >= clear_windows:
                active = False
                positive_streak = negative_streak = 0


def _events_from_windows(run):
    # Standalone JSONL inputs can omit original sample-level annotations.
    start = end = None
    for row in run:
        time_s = float(row["window_end_s"])
        if row.get("truth") == 1:
            start = time_s if start is None else start
            end = nextafter(time_s, inf)
        elif row.get("truth") == 0 and start is not None:
            yield start, end, end
            start = end = None
    if start is not None:
        yield start, end, end


def _event_metrics(rows, prediction_key, stride_s, direct_alarm_key, alarm_clear_windows,
                   annotations=None, normal_samples=None, sample_rate_hz=1):
    by_run = defaultdict(list)
    for row in rows:
        by_run[str(row["run_id"])].append(row)

    true_event_count = alarm_count = 0
    normal_seconds = 0.0
    matched_delays: list[float] = []
    false_alarms = duplicate_alarms = uncertain_alarms = 0
    for run_id, run in by_run.items():
        run.sort(key=lambda row: float(row["window_end_s"]))
        normal_seconds += (
            normal_samples[run_id] / sample_rate_hz if normal_samples is not None
            else sum(row.get("truth") == 0 for row in run) * stride_s
        )
        if annotations is None:
            intervals = list(_events_from_windows(run))
        else:
            intervals = [
                (event["start_index"] / sample_rate_hz,
                 event["end_index_exclusive"] / sample_rate_hz,
                 event["recovery_end_index_exclusive"] / sample_rate_hz)
                for event in annotations.get(run_id, ())
            ]
        true_event_count += len(intervals)
        matched = set()
        for alarm in alarm_starts(run, prediction_key, alarm_clear_windows,
                                  stride_s=stride_s, direct_alarm_key=direct_alarm_key):
            alarm_count += 1
            time_s = float(alarm["window_end_s"])
            interval = next((index for index, (start, end, _) in enumerate(intervals)
                             if start <= time_s < end), None)
            if interval is not None:
                if interval in matched:
                    duplicate_alarms += 1
                else:
                    matched.add(interval)
                    matched_delays.append(time_s - intervals[interval][0])
            elif annotations is not None and any(end <= time_s < recovery
                                                for _, end, recovery in intervals):
                uncertain_alarms += 1
            elif annotations is None and alarm.get("truth") == -1:
                uncertain_alarms += 1
            else:
                false_alarms += 1
    hits = len(matched_delays)
    return {
        "true_events": true_event_count,
        "alarm_events": alarm_count,
        "matched_events": hits,
        "false_alarm_events": false_alarms,
        "duplicate_alert_events": duplicate_alarms,
        "unmatched_unknown_windows": uncertain_alarms,
        "missed_events": true_event_count - hits,
        "event_precision": hits / (alarm_count - uncertain_alarms) if alarm_count > uncertain_alarms else 0.0,
        "event_precision_including_unknown": hits / alarm_count if alarm_count else 0.0,
        "event_precision_after_in_event_dedup": (
            hits / (hits + false_alarms) if hits or false_alarms else 0.0
        ),
        "event_recall": hits / true_event_count if true_event_count else None,
        "median_detection_delay_s": median(matched_delays) if matched_delays else None,
        "false_alarms_per_normal_hour": false_alarms / (normal_seconds / 3600) if normal_seconds else None,
        "normal_hours_evaluated": normal_seconds / 3600,
    }


def evaluate(rows: list[dict[str, Any]], stride_s: float = 5.0,
             alarm_clear_windows: int = 2, *, annotations=None, normal_samples=None,
             sample_rate_hz: float = 1) -> dict[str, Any]:
    evaluated = [row for row in rows if row.get("truth") in (0, 1)]
    return {
        "window": {
            "fixed_rule": _window_metrics(evaluated, "fixed_anomaly"),
            "agent": _window_metrics(evaluated, "agent_anomaly"),
        },
        "event": {
            "fixed_rule": _event_metrics(rows, "fixed_anomaly", stride_s, None, alarm_clear_windows,
                                         annotations, normal_samples, sample_rate_hz),
            "agent": _event_metrics(rows, "agent_anomaly", stride_s, "agent_direct_alarm",
                                    alarm_clear_windows, annotations, normal_samples, sample_rate_hz),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay detector windows and compare the agent against the two-of-three rule")
    parser.add_argument("--input", required=True, help="JSONL; one anonymous run window per line")
    parser.add_argument("--output", required=True, help="Result JSON path (includes tool-call logs and metrics)")
    parser.add_argument("--limit", type=int, help="Optional chronological prefix for a development smoke test")
    parser.add_argument("--offline", action="store_true", help="Use the fixed rule for the agent column; makes no API calls")
    parser.add_argument("--stride-s", type=float, default=5.0, help="Window step used for normal-hours exposure")
    parser.add_argument("--alarm-clear-windows", type=int, choices=(2, 4, 6, 12, 18, 24, 36),
                        default=2, help="Consecutive negative windows required to close an event alert")
    args = parser.parse_args()

    cases = []
    with open(args.input, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if line.strip():
                case = json.loads(line)
                if not case.get("run_id") or "window_end_s" not in case:
                    raise ValueError(f"line {line_number} is missing run_id/window_end_s")
                cases.append(case)
    cases.sort(key=lambda c: (str(c["run_id"]), float(c["window_end_s"])))
    if args.limit is not None:
        cases = cases[:max(0, args.limit)]

    agent = ToolCallingAgent()
    results = []
    for case in cases:
        rule = fixed_rule(case)
        result = rule if args.offline else agent.run(case)
        results.append({
            "run_id": str(case["run_id"]),
            "window_end_s": case["window_end_s"],
            "truth": case.get("truth"),
            "fault_class": case.get("fault_class"),
            "fixed_anomaly": rule["decision"] == "异常确认",
            "agent_anomaly": result["decision"] == "异常确认",
            "fixed_fault_type": rule["fault_type"],
            "agent_result": result,
        })
    report = {
        "input": str(Path(args.input)),
        "n_windows": len(results),
        "api_mode": not args.offline,
        "metrics": evaluate(results, stride_s=args.stride_s,
                            alarm_clear_windows=args.alarm_clear_windows),
        "windows": results,
    }
    with open(args.output, "w", encoding="utf-8") as target:
        json.dump(report, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print(json.dumps({"n_windows": len(results), "metrics": report["metrics"], "output": args.output}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
