"""Chronological JSONL replay and rule-vs-agent comparison."""

from __future__ import annotations

import argparse
import json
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


def _event_metrics(
    rows: list[dict[str, Any]], prediction_key: str, stride_s: float = 5.0,
    direct_alarm_key: str | None = None,
    alarm_clear_windows: int = 2,
) -> dict[str, Any]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_run[str(row["run_id"])].append(row)
    true_events: list[tuple[str, float, float]] = []
    alarm_events: list[tuple[str, float]] = []
    normal_seconds = 0.0
    for run_id, run in by_run.items():
        run.sort(key=lambda r: float(r["window_end_s"]))
        normal_seconds += sum(1 for r in run if r.get("truth") == 0) * stride_s

        # Unknown/mixed-label windows are skipped, preserving event continuity;
        # an explicitly normal window closes the true event.
        event_start = event_end = None
        for row in run:
            truth = row.get("truth")
            time_s = float(row["window_end_s"])
            if truth == 1:
                if event_start is None:
                    event_start = time_s
                event_end = time_s
            elif truth == 0 and event_start is not None:
                true_events.append((run_id, event_start, event_end))
                event_start = event_end = None
        if event_start is not None:
            true_events.append((run_id, event_start, event_end))

        active = False
        positive_streak = negative_streak = 0
        previous_time = None
        for row in run:
            positive = bool(row[prediction_key])
            time_s = float(row["window_end_s"])
            if previous_time is not None and time_s - previous_time != stride_s:
                active = False
                positive_streak = negative_streak = 0
            previous_time = time_s
            if direct_alarm_key and row.get(direct_alarm_key) and not active:
                active = True
                alarm_events.append((run_id, time_s))
                positive_streak = 0
                negative_streak = 0
                continue
            if not active:
                positive_streak = positive_streak + 1 if positive else 0
                if positive_streak >= 2:
                    active = True
                    alarm_events.append((run_id, time_s))
                    negative_streak = 0
            else:
                negative_streak = negative_streak + 1 if not positive else 0
                if negative_streak >= alarm_clear_windows:
                    active = False
                    positive_streak = 0
                    negative_streak = 0

    unmatched = set(range(len(true_events)))
    matched = set()
    matched_delays: list[float] = []
    false_alarms = 0
    duplicate_alarms = 0
    uncertain_alarms = 0
    truth_by_time = {
        (str(r["run_id"]), float(r["window_end_s"])): r.get("truth") for r in rows
    }
    for run_id, alarm_time in alarm_events:
        containing_event = next((
            idx for idx, event in enumerate(true_events)
            if event[0] == run_id and event[1] <= alarm_time <= event[2]
        ), None)
        if containing_event is None:
            if truth_by_time.get((run_id, alarm_time)) == -1:
                uncertain_alarms += 1
            else:
                false_alarms += 1
        elif containing_event in matched:
            # Re-alerts inside an already detected incident are duplicates, not
            # independent false alarms against normal operation.
            duplicate_alarms += 1
        else:
            _, start, _ = true_events[containing_event]
            unmatched.remove(containing_event)
            matched.add(containing_event)
            matched_delays.append(alarm_time - start)
    return {
        "true_events": len(true_events),
        "alarm_events": len(alarm_events),
        "matched_events": len(matched_delays),
        "false_alarm_events": false_alarms,
        "duplicate_alert_events": duplicate_alarms,
        "unmatched_unknown_windows": uncertain_alarms,
        "missed_events": len(unmatched),
        "event_precision": len(matched_delays) / (len(alarm_events) - uncertain_alarms) if len(alarm_events) > uncertain_alarms else 0.0,
        "event_precision_including_unknown": len(matched_delays) / len(alarm_events) if alarm_events else 0.0,
        "event_precision_after_in_event_dedup": (
            len(matched_delays) / (len(matched_delays) + false_alarms)
            if matched_delays or false_alarms else 0.0
        ),
        "event_recall": len(matched_delays) / len(true_events) if true_events else None,
        "median_detection_delay_s": median(matched_delays) if matched_delays else None,
        "false_alarms_per_normal_hour": false_alarms / (normal_seconds / 3600) if normal_seconds else None,
        "normal_hours_evaluated": normal_seconds / 3600,
    }


def evaluate(rows: list[dict[str, Any]], stride_s: float = 5.0,
             alarm_clear_windows: int = 2) -> dict[str, Any]:
    evaluated = [row for row in rows if row.get("truth") in (0, 1)]
    return {
        "window": {
            "fixed_rule": _window_metrics(evaluated, "fixed_anomaly"),
            "agent": _window_metrics(evaluated, "agent_anomaly"),
        },
        "event": {
            "fixed_rule": _event_metrics(rows, "fixed_anomaly", stride_s,
                                         alarm_clear_windows=alarm_clear_windows),
            "agent": _event_metrics(rows, "agent_anomaly", stride_s,
                                    direct_alarm_key="agent_direct_alarm",
                                    alarm_clear_windows=alarm_clear_windows),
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
