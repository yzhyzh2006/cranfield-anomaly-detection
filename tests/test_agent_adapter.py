import unittest
from collections import Counter
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from cranfield_agent.tools import EvidenceTools
from cranfield_agent.replay import evaluate
from src.agent_replay import (
    AlarmDiagnosis,
    build_case,
    apply_episode_results,
    candidate_episodes,
    detector_vote_pattern,
    evaluation_event_inventory,
    load_channel_metadata,
    load_detector_rows,
    load_fault_candidates,
    load_raw_runs,
    load_auxiliary_pressure_references,
    alarm_starts,
    load_review_thresholds,
    load_selected_pca_evidence,
    run_replay,
    select_candidate_budget,
    summarize_episode,
    validate_runtime_version,
    reviewed_episode_ids_from_logs,
    review_signature,
    replay_saved_log,
    saved_alarm_policy,
)
from cranfield_agent.agent import ToolCallingAgent


class SavedAlarmPolicyTests(unittest.TestCase):
    def test_legacy_summary_recovers_two_window_settings_from_saved_metrics(self):
        rows = [
            {"run_id": "r1", "window_end_s": i * 5, "truth": int(i in (1, 2)),
             "fixed_anomaly": i in (1, 2), "agent_anomaly": i in (1, 2)}
            for i in range(4)
        ]
        summary = {"metrics": evaluate(rows)}
        policy, source = saved_alarm_policy(summary, rows)
        self.assertEqual(policy["negative_windows_to_clear"], 2)
        self.assertEqual(source, "legacy_v8_default_verified")
        summary["metrics"]["event"]["agent"]["alarm_events"] += 1
        with self.assertRaisesRegex(ValueError, "do not match"):
            saved_alarm_policy(summary, rows)


class ExistingProjectAdapterTests(unittest.TestCase):
    def test_pressure_gate_uses_nonfault_calibration_and_disables_on_overlap(self):
        import numpy as np
        from src.operating_state import fit_f6_pressure_gate
        values = np.array([0.01, 0.05, 0.10, 0.10])
        targets = np.array([False, False, True, True])
        self.assertAlmostEqual(fit_f6_pressure_gate(values, targets, np.array([0.06])), 0.08)
        self.assertIsNone(fit_f6_pressure_gate(values, targets, np.array([0.11])))

    def test_resume_key_depends_on_evidence_and_config_without_labels(self):
        case = {"truth": 0, "fault_class": 0, "scores": {"pca": 0.4}}
        original = review_signature(["model-A"], ["run", 5], case)
        self.assertEqual(original, review_signature(["model-A"], ["run", 5],
                         {**case, "truth": 1, "scores": {"pca": 0.4 + 1e-16}}))
        self.assertNotEqual(original, review_signature(["model-B"], ["run", 5], case))
        self.assertNotEqual(original, review_signature(["model-A"], ["run", 10], case))
        self.assertNotEqual(original, review_signature(["model-A"], ["run", 5],
                            {**case, "scores": {"pca": 0.5}}))

    def test_followup_uses_only_contiguous_positive_windows_of_one_alarm(self):
        tracker = AlarmDiagnosis()
        def step(t, fault, positive=True, direct=False):
            return tracker.step({"window_end_s": t, "end_index": t, "agent_anomaly": positive,
                                 "agent_fault_type": fault, "agent_direct_alarm": direct}, fault)
        self.assertIsNone(step(0, "待确认", direct=True))
        self.assertIsNone(step(5, "F2"))
        self.assertIsNone(step(15, "F2"))  # gap closes the previous alarm
        self.assertIsNone(step(20, "F2"))
        self.assertIsNone(step(25, "F2"))
        self.assertEqual(step(30, "F2"), {"alarm_index": 20, "fault_type": "F2", "time_s": 30})
        self.assertIsNone(step(35, "F2"))
        self.assertIsNone(step(40, "待确认", False))
        self.assertIsNone(step(45, "待确认", False))
        self.assertIsNone(step(50, "待确认", direct=True))
        self.assertIsNone(step(55, "F1"))
        self.assertIsNone(step(60, "F1"))
        self.assertEqual(step(65, "F1")["alarm_index"], 50)

    def test_auxiliary_reference_uses_only_normal_fit_arrays(self):
        import numpy as np
        from src.agent_replay import PREPARED_DIR
        references = load_auxiliary_pressure_references()
        protocol = json.loads((PREPARED_DIR / "splits.json").read_text(encoding="utf-8"))
        for fold, reference in references.items():
            values = []
            for run_id in protocol["folds"][fold]["normal_fit"]:
                with np.load(PREPARED_DIR / "runs" / f"{run_id}.npz") as archive:
                    values.extend(archive["pt417_pressure"].tolist())
            self.assertAlmostEqual(reference["p99"], float(np.quantile(values, .99)))

    def test_diagnosis_alarm_starts_accepts_direct_confirmation_at_actual_time(self):
        rows = [{"end_index": index * 5, "agent_anomaly": index == 2,
                 "agent_direct_alarm": index == 2} for index in range(5)]
        starts = list(alarm_starts(rows, "agent_anomaly"))
        self.assertEqual([row["end_index"] for row in starts], [10])

    @classmethod
    def setUpClass(cls):
        cls.records = load_detector_rows()
        cls.candidates = load_fault_candidates()
        cls.channel_names, cls.units = load_channel_metadata()

    def test_exports_align_and_candidate_budget_is_deterministic(self):
        selected_a, episode_count, episodes = select_candidate_budget(self.records, 6)
        selected_b, _, _ = select_candidate_budget(self.records, 6)
        self.assertEqual(len(self.records), 25166)
        self.assertEqual(len(self.candidates), len(self.records))
        self.assertTrue(all(len(values) == 2 for values in self.candidates.values()))
        self.assertEqual(sum(len(ep["candidate_keys"]) for ep in episodes), 12773)
        self.assertEqual([ep["episode_id"] for ep in selected_a], [ep["episode_id"] for ep in selected_b])
        self.assertEqual(len(selected_a), 6)
        self.assertEqual(Counter(
            ep["vote_pattern"] for ep in selected_a
        ), {1: 2, 2: 2, 3: 2})
        self.assertEqual(len({ep["run_id"] for ep in selected_a}), 6)
        relabelled = {key: {**row, "truth": 1 - row["truth"]} for key, row in self.records.items()}
        selected_relabelled, _, _ = select_candidate_budget(relabelled, 6)
        self.assertEqual([ep["episode_id"] for ep in selected_relabelled], [ep["episode_id"] for ep in selected_a])
        self.assertGreater(episode_count, 0)
        excluded = {ep["episode_id"] for ep in selected_a}
        new_sample, _, _ = select_candidate_budget(self.records, 6, excluded_episode_ids=excluded)
        self.assertEqual(len(new_sample), 6)
        self.assertFalse(excluded & {ep["episode_id"] for ep in new_sample})

    def test_event_inventory_counts_each_labeled_event_once_across_outer_folds(self):
        from src.agent_replay import PREPARED_DIR
        inventory = evaluation_event_inventory(
            PREPARED_DIR / "events.csv", PREPARED_DIR / "splits.json"
        )
        self.assertEqual(inventory["annotated_events_total"], 19)
        self.assertEqual(inventory["unique_fault_runs_total"], 16)
        self.assertEqual(inventory["independent_event_count"], 19)
        self.assertEqual(
            sum(item["annotated_events"] for item in inventory["held_out_by_fold"].values()),
            19,
        )

    def test_runtime_model_version_mismatch_is_explicit(self):
        import src.agent_replay as replay
        original = replay.sklearn.__version__
        replay.sklearn.__version__ = "1.7.2"
        try:
            with self.assertRaisesRegex(RuntimeError, "1.9.1"):
                validate_runtime_version()
            self.assertEqual(validate_runtime_version(allow_mismatch=True), "1.7.2")
        finally:
            replay.sklearn.__version__ = original

    def test_review_thresholds_come_from_normal_calibration_and_expand_candidate_gate(self):
        thresholds, metadata = load_review_thresholds(0.95)
        self.assertEqual(metadata["source"], "normal_calibration only")
        self.assertEqual(metadata["quantile"], 0.95)
        baseline_candidates = sum(
            sum(row["scores"][name] > row["thresholds"][name]
                for name in ("rf", "pca", "isolation_forest")) > 0
            for row in self.records.values()
        )
        review_candidates = sum(
            sum(row["scores"][name] > thresholds[key[0]][name]
                for name in ("rf", "pca", "isolation_forest")) > 0
            for key, row in self.records.items()
        )
        self.assertEqual(baseline_candidates, 12773)
        self.assertEqual(review_candidates, 14814)
        self.assertTrue(all(
            thresholds[fold][name] < self.records[next(k for k in self.records if k[0] == fold)]["thresholds"][name]
            for fold in thresholds for name in thresholds[fold]
        ))
        episodes = candidate_episodes(self.records, review_thresholds=thresholds)
        relabelled = {key: {**row, "truth": 1 - row["truth"]} for key, row in self.records.items()}
        relabelled_episodes = candidate_episodes(relabelled, review_thresholds=thresholds)
        self.assertEqual(
            [(ep["episode_id"], ep["representative_key"]) for ep in episodes],
            [(ep["episode_id"], ep["representative_key"]) for ep in relabelled_episodes],
        )

    def test_lower_review_quantile_expands_queue_without_changing_main_thresholds(self):
        t95, _ = load_review_thresholds(0.95)
        t90, _ = load_review_thresholds(0.90)
        n95 = sum(detector_vote_pattern(row, t95[key[0]]) > 0 for key, row in self.records.items())
        n90 = sum(detector_vote_pattern(row, t90[key[0]]) > 0 for key, row in self.records.items())
        self.assertEqual(n95, 14814)
        self.assertEqual(n90, 15479)
        self.assertTrue(all(t90[fold][name] <= t95[fold][name] for fold in t90 for name in t90[fold]))

    def test_selected_pca_residuals_reconstruct_exported_scores(self):
        selected, _, _ = select_candidate_budget(self.records, 2)
        reps = {ep["representative_key"] for ep in selected}
        evidence = load_selected_pca_evidence(self.records, reps, self.channel_names)
        self.assertEqual(set(evidence), reps)
        for key, item in evidence.items():
            self.assertEqual(len(item["pca_residual_by_channel"]), 23)
            self.assertAlmostEqual(
                sum(item["pca_residual_by_channel"].values()),
                self.records[key]["scores"]["pca"],
                places=5,
            )

    def test_case_tools_use_model_candidates_and_no_ground_truth(self):
        selected, _, all_episodes = select_candidate_budget(self.records, 1)
        episode = next(ep for ep in all_episodes if ep["representative_key"] in self.candidates)
        key = episode["representative_key"]
        record = self.records[key]
        history = sorted(
            ((k, r) for k, r in self.records.items() if k[2] == key[2]),
            key=lambda item: item[1]["window_end_s"],
        )
        pca = load_selected_pca_evidence(self.records, {key}, self.channel_names)
        raw = load_raw_runs({key[2]})
        review_thresholds, _ = load_review_thresholds(0.95)
        case = build_case(key, record, history, self.candidates, pca, raw,
                          self.channel_names, self.units, 1, review_thresholds)
        prompt_view = ToolCallingAgent._public_case(case)
        self.assertNotIn("truth", prompt_view)
        self.assertNotIn("fault_class", prompt_view)
        self.assertTrue(prompt_view["review_candidate"])
        tools = EvidenceTools(case)
        channel_result = tools.execute("get_channel_evidence", {"run_id": case["run_id"]})
        signal_result = tools.execute("get_signal_context", {
            "run_id": case["run_id"], "channel": self.channel_names[0], "lookback_s": 30,
        })
        self.assertTrue(channel_result["channels"])
        self.assertLessEqual(signal_result["observed_at_s"], case["window_end_s"])
        candidate_result = tools.execute("get_fault_candidates", {"run_id": case["run_id"]})
        self.assertTrue(candidate_result["candidates"])
        self.assertNotIn("fault_class", str(candidate_result))

    def test_normal_windows_receive_inferred_fault_candidates_without_truth_lookup(self):
        key = next(key for key, row in self.records.items() if row["truth"] == 0)
        self.assertIn(key, self.candidates)
        self.assertEqual(len(self.candidates[key]), 2)
        self.assertTrue(all(item["fault_type"] in {f"F{i}" for i in range(1, 7)}
                            for item in self.candidates[key]))

    def test_episodes_merge_short_candidate_gaps_but_keep_run_boundaries(self):
        row = {
            "scores": {"rf": 1, "pca": 0, "isolation_forest": 0},
            "thresholds": {"rf": 0, "pca": 1, "isolation_forest": 1},
            "window_end_s": 0,
        }
        records = {}
        for run, times in (("r1", [0, 5, 15, 40]), ("r2", [5])):
            for t in times:
                key = ("A", "fault_test", run, t, t + 29)
                records[key] = {**row, "window_end_s": float(t)}
        episodes = candidate_episodes(records, max_gap_s=10)
        self.assertEqual([(e["run_id"], e["candidate_window_count"]) for e in episodes],
                         [("r1", 3), ("r1", 1), ("r2", 1)])

    def test_long_candidate_stream_is_split_into_bounded_review_segments(self):
        records = {}
        for t in range(0, 31, 5):
            key = ("A", "fault_test", "r1", t, t + 29)
            records[key] = {
                "window_end_s": float(t),
                "scores": {"rf": 1, "pca": 0, "isolation_forest": 0},
                "thresholds": {"rf": 0, "pca": 1, "isolation_forest": 1},
            }
        episodes = candidate_episodes(records, max_gap_s=10, max_episode_duration_s=10)
        self.assertEqual([ep["candidate_window_count"] for ep in episodes], [3, 3, 1])
        self.assertTrue(all(ep["duration_s"] <= 10 for ep in episodes))

    def test_episode_decision_is_reused_for_all_episode_windows(self):
        rows = [
            {"episode_id": "e1", "episode_api_selected": True, "api_episode_representative": i == 2,
             "agent_anomaly": False, "fixed_fault_type": "待确认",
             "agent_direct_alarm": False,
             "end_index": i * 5, "agent_result": {"fault_type": "待确认", "tool_calls": []}}
            for i in range(3)
        ]
        decision = {
            "run_id": "r", "decision_time": 10, "decision": "异常确认", "fault_type": "F3",
            "evidence_ids": ["ev_1"], "reason": "evidence", "model": "deepseek-chat",
            "prompt_version": "v1", "fallback_reason": None, "tool_calls": [{"tool": "x"}],
        }
        apply_episode_results(rows, {"e1": decision})
        self.assertEqual([row["agent_anomaly"] for row in rows], [False, False, True])
        self.assertFalse(rows[0]["agent_direct_alarm"])
        rows[2]["agent_direct_alarm"] = True
        self.assertEqual([row["agent_fault_type"] for row in rows], ["待确认", "待确认", "F3"])
        self.assertEqual(len(rows[0]["agent_result"]["tool_calls"]), 0)
        self.assertEqual(len(rows[2]["agent_result"]["tool_calls"]), 1)

    def test_episode_context_summarizes_score_persistence_without_labels(self):
        records = {}
        for i, t in enumerate((10.0, 15.0, 20.0)):
            key = ("A", "fault_test", "r1", i * 5, i * 5 + 29)
            records[key] = {
                "window_end_s": t,
                "scores": {"rf": 0.7 + i * 0.1, "pca": 3.0 + i, "isolation_forest": 0.3},
                "thresholds": {"rf": 0.85, "pca": 10.0, "isolation_forest": 0.5},
            }
        episode = {
            "episode_id": "e1", "fold": "A", "run_id": "r1", "role": "fault_test",
            "keys": list(records), "candidate_keys": list(records),
            "start_time_s": 10.0, "end_time_s": 20.0, "duration_s": 10.0,
            "window_count": 3, "candidate_window_count": 3,
            "peak_detector_votes": 2, "peak_baseline_votes": 0,
        }
        context = summarize_episode(records, episode, {}, {
            "A": {"rf": 0.5, "pca": 2.0, "isolation_forest": 0.25}
        })
        self.assertEqual(context["detector_summary"]["rf"]["windows_above_review_threshold"], 3)
        self.assertEqual(context["detector_summary"]["rf"]["windows_above_main_threshold"], 1)

    def test_budget_replay_calls_once_per_episode_and_marks_only_test_sample(self):
        class FakeAgent:
            model = "mock"
            base_url = "mock://local"
            max_tool_calls = 4

            def __init__(self):
                self.calls = []

            def run(self, case):
                self.calls.append(case)
                return {
                    "run_id": case["run_id"], "decision_time": case["window_end_s"],
                    "decision": "异常确认", "fault_type": "F3", "evidence_ids": ["ev_fake"],
                    "reason": "mock response", "model": "mock", "prompt_version": "test",
                    "agent_response": {"content": "{}"}, "tool_calls": [{"tool": "mock"}],
                    "fallback_reason": None, "elapsed_ms": 1.0,
                }

        fake = FakeAgent()
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}), \
                patch("src.agent_replay.ToolCallingAgent", return_value=fake):
            summary = run_replay(api_window_budget=5, allow_version_mismatch=True,
                                 output_dir=Path(directory))
            with (Path(directory) / "windows.jsonl").open(encoding="utf-8") as stream:
                log = [json.loads(line) for line in stream]
            first_cases = list(fake.calls)
            resumed = run_replay(all_unreviewed=True, allow_version_mismatch=True,
                                 output_dir=Path(directory))
            self.assertEqual(resumed["api_episodes_reused"], 5)
            self.assertEqual(len(fake.calls), resumed["candidate_episodes"])
            self.assertEqual(resumed["api_episodes_successful_in_metrics"], resumed["candidate_episodes"])
            self.assertEqual(resumed["api_episodes_attempted"], resumed["candidate_episodes"] - 5)
            again = run_replay(all_unreviewed=True, allow_version_mismatch=True,
                               output_dir=Path(directory))
            self.assertEqual(again["api_episodes_attempted"], 0)
            self.assertEqual(again["api_episodes_reused"], resumed["candidate_episodes"])
            for field in ("metrics", "event_diagnosis", "paired_api_review"):
                self.assertEqual(again[field], resumed[field])
            with tempfile.TemporaryDirectory() as cached_dir, \
                    patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "OPENAI_API_KEY": ""}), \
                    patch("src.agent_replay.ToolCallingAgent",
                          side_effect=AssertionError("Saved replay must not create an API client")):
                cached = replay_saved_log(Path(directory) / "windows.jsonl", Path(cached_dir))
                self.assertEqual(cached["cached_replay"]["new_api_requests"], 0)
                self.assertEqual(cached["metrics"], again["metrics"])
                self.assertEqual(cached["event_diagnosis"], again["event_diagnosis"])
        self.assertEqual(summary["api_windows_attempted"], 5)
        self.assertEqual(summary["api_episodes_attempted"], 5)
        self.assertEqual(len(first_cases), 5)
        self.assertEqual(len({case["episode"]["episode_id"] for case in first_cases}), 5)
        self.assertGreater(summary["budgeted_subset_evaluation"]["submitted_windows"], 5)
        self.assertEqual(summary["episode_subset_evaluation"]["submitted_episodes"], 5)
        for case in first_cases:
            self.assertEqual(case["episode"]["start_time_s"], case["window_end_s"])
            self.assertEqual(case["episode"]["end_time_s"], case["window_end_s"])
            self.assertEqual(case["episode"]["segment_window_count"], 1)
            self.assertIn("normal_score", case["operating_state"])
            self.assertIn("decision", ToolCallingAgent._public_case(case)["local_assessment"])
            self.assertNotIn("truth", ToolCallingAgent._public_case(case))
            episode_rows = [row for row in log if row["episode_id"] == case["episode"]["episode_id"]]
            self.assertTrue(episode_rows)
            rep = next(row for row in episode_rows if row["api_episode_representative"])
            self.assertTrue(rep["agent_anomaly"])
            self.assertTrue(all(
                row["agent_anomaly"] == row["local_expert_anomaly"]
                for row in episode_rows if not row["api_episode_representative"]
            ))

    def test_reviewed_episode_loader_ignores_failed_api_fallbacks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "windows.jsonl"
            records = [
                {"episode_id": "success", "api_episode_representative": True,
                 "agent_result": {"fallback_reason": None, "model": "deepseek-flash"}},
                {"episode_id": "failed", "api_episode_representative": True,
                 "agent_result": {"fallback_reason": "HTTP 401", "model": "deepseek-flash"}},
                {"episode_id": "baseline", "api_episode_representative": False,
                 "agent_result": {"fallback_reason": None, "model": None}},
            ]
            path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            self.assertEqual(reviewed_episode_ids_from_logs([path]), {"success"})


if __name__ == "__main__":
    unittest.main()
