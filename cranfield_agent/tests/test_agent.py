import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from pathlib import Path

from cranfield_agent.agent import ApiConfigurationError, PROMPT_VERSION, ToolCallingAgent, fixed_rule
from cranfield_agent.replay import evaluate
from cranfield_agent.tools import EvidenceTools


EXAMPLE = Path(__file__).parents[1] / "examples" / "window.json"


def load_case():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


class EvidenceToolsTests(unittest.TestCase):
    def test_auxiliary_pressure_is_visible_without_future_sample_leak(self):
        case = load_case()
        case["auxiliary_pressure_reference"] = {"source": "normal_fit only", "p99": 0.02}
        case["signal_points"].extend([
            {"time_s": 240, "channels": {"two_inch_line_pressure": {"value": 0.4, "unit": "MPa"}}},
            {"time_s": 999, "channels": {"two_inch_line_pressure": {"value": 99, "unit": "MPa"}}},
        ])
        result = EvidenceTools(case).execute("get_channel_evidence", {"run_id": case["run_id"]})
        auxiliary = result["auxiliary_pressure_evidence"]
        self.assertEqual(auxiliary["recent_raw_signal"]["maximum"], 0.4)
        self.assertEqual(auxiliary["normal_fit_reference"]["source"], "normal_fit only")
        self.assertFalse(auxiliary["used_in_primary_detectors"])

    def test_history_excludes_future_and_emits_verifiable_evidence(self):
        case = load_case()
        tools = EvidenceTools(case)
        result = tools.execute("get_score_history", {"run_id": "run_017"})
        times = [item["observed_at_s"] for item in result["items"]]
        self.assertEqual(times, [130.0, 185.0, 245.0])
        self.assertTrue(tools.validate_citations([result["items"][-1]["evidence_id"]])[0])
        self.assertFalse(tools.validate_citations(["invented"])[0])

    def test_channel_and_signal_evidence_are_point_in_time(self):
        case = load_case()
        tools = EvidenceTools(case)
        channels = tools.execute("get_channel_evidence", {"run_id": "run_017", "top_k": 1})
        self.assertEqual(channels["channels"][0]["channel"], "PT401_pressure")
        signal = tools.execute("get_signal_context", {"run_id": "run_017", "channel": "PT401_pressure", "lookback_s": 30})
        signal_channel = signal["channels"][0]
        self.assertEqual([p["time_s"] for p in signal_channel["samples"]], [220.0, 230.0, 245.0])
        self.assertAlmostEqual(signal_channel["summary"]["delta"], 7.7)
        self.assertEqual(channels["channels"][0]["raw_signal_measurement_unit"], "kPa")
        self.assertEqual(channels["channels"][0]["recent_raw_signal"]["measurement_unit"], "kPa")
        self.assertNotIn("unit", channels["channels"][0])

    def test_signal_context_can_summarize_multiple_channels_in_one_tool_call(self):
        tools = EvidenceTools(load_case())
        result = tools.execute("get_signal_context", {
            "run_id": "run_017", "channels": ["PT401_pressure", "FT201_air_flow"], "lookback_s": 30,
        })
        self.assertEqual([item["channel"] for item in result["channels"]], ["PT401_pressure", "FT201_air_flow"])
        self.assertEqual(len(tools.call_log), 1)

    def test_mismatched_run_is_rejected(self):
        with self.assertRaises(ValueError):
            EvidenceTools(load_case()).execute("get_fault_candidates", {"run_id": "other"})


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("urllib.request.urlopen",
                                side_effect=AssertionError("Unexpected external HTTP in unit test")))

    def test_invalid_key_stops_replay_without_local_success(self):
        error = HTTPError("https://example.invalid", 401, "unauthorized", {}, None)
        with patch("urllib.request.urlopen", side_effect=error) as post:
            with self.assertRaisesRegex(ApiConfigurationError, "401"):
                ToolCallingAgent(api_key="test").run(load_case())
            self.assertEqual(post.call_count, 1)

    def test_sampling_gap_breaks_alarm_streak(self):
        rows = [{"run_id": "r", "window_end_s": t, "truth": 0,
                 "agent_anomaly": True, "fixed_anomaly": True} for t in (0, 10)]
        self.assertEqual(evaluate(rows)["event"]["agent"]["alarm_events"], 0)

    def test_alternative_requires_both_cited_classifier_and_sensor(self):
        case = load_case()
        case["observations"] = []
        case["standardized_deviation_by_channel"] = {"water_input_flow": -4.2}
        case["signal_points"] = [{"time_s": case["window_end_s"],
                                  "channels": {"water_input_flow": {"value": 1.5, "unit": "kg/s"}}}]
        case["fault_candidates"] = [{"fault_type": "F2", "score": 0.8}]
        tools = EvidenceTools(case)
        args = {"run_id": case["run_id"]}
        sensor = tools.execute("get_channel_evidence", args)["evidence_id"]
        classifier = tools.execute("get_fault_candidates", args)["evidence_id"]
        self.assertFalse(tools.supports_alternative([classifier], "F2"))
        self.assertFalse(tools.supports_alternative([sensor], "F2"))
        self.assertTrue(tools.supports_alternative([classifier, sensor], "F2"))
        self.assertIn("water_input_flow 末值 1.5", tools.observed_facts([sensor])[0])

    def test_f6_requires_cited_measurement_even_if_pressure_was_read(self):
        case = load_case()
        case["signal_points"].append({"time_s": 245, "channels": {
            "two_inch_line_pressure": {"value": 0.2, "unit": "MPa"}}})
        for cite_pressure, persistent in ((False, True), (True, False), (True, True)):
            case["operating_state"] = {"persistent_f6_support": persistent}
            agent = ToolCallingAgent(api_key="test")
            def review(case, tools):
                args = {"run_id": case["run_id"]}
                pressure = tools.execute("get_channel_evidence", args)
                scores = tools.execute("get_score_history", args)["items"][-1]
                evidence = pressure if cite_pressure else scores
                return {"run_id": case["run_id"], "decision_time": case["window_end_s"],
                        "decision": "异常确认", "fault_type": "F6", "reason": "复核",
                        "evidence_ids": [evidence["evidence_id"]]}, {}
            agent._call_model = review
            result = agent.run(case)
            self.assertIsNone(result["fallback_reason"])
            self.assertEqual(result["fault_type"], "F6" if cite_pressure and persistent else "待确认")
            self.assertNotIn("复核", result["reason"])
            self.assertEqual(result["model_reason_unverified"], "复核")

    def test_fixed_rule_two_of_three(self):
        result = fixed_rule(load_case())
        self.assertEqual(result["decision"], "异常确认")
        self.assertEqual(result["fault_type"], "F3")

    def test_missing_credentials_returns_baseline_and_records_fallback(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "OPENAI_API_KEY": ""}):
            result = ToolCallingAgent().run(load_case())
        self.assertEqual(result["decision"], "异常确认")
        self.assertIn("DEEPSEEK_API_KEY", result["fallback_reason"])

    def test_explicit_empty_credentials_do_not_inherit_environment(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-environment-key"}):
            result = ToolCallingAgent(api_key="").run(load_case())
        self.assertIn("DEEPSEEK_API_KEY", result["fallback_reason"])

    def test_annotated_boundaries_include_mixed_onset_and_exclude_recovery(self):
        rows = [
            {"run_id": "r", "window_end_s": t, "truth": 1 if t in (10, 15) else -1,
             "fixed_anomaly": False, "agent_anomaly": t in (5, 20, 35),
             "agent_direct_alarm": t in (5, 20, 35)}
            for t in range(0, 36, 5)
        ]
        events = {"r": [{"start_index": 3, "end_index_exclusive": 20,
                         "recovery_end_index_exclusive": 23}]}
        event = evaluate(rows, annotations=events, normal_samples={"r": 20})["event"]["agent"]
        self.assertEqual(event["matched_events"], 1)
        self.assertEqual(event["median_detection_delay_s"], 2)
        self.assertEqual(event["unmatched_unknown_windows"], 1)
        self.assertEqual(event["false_alarm_events"], 1)
        self.assertAlmostEqual(event["false_alarms_per_normal_hour"], 180)

    def test_model_output_must_cite_actual_tool_evidence(self):
        tools = EvidenceTools(load_case())
        self.assertEqual(tools.validate_citations(["made_up"]), (False, "unknown evidence id: made_up"))

    def test_candidate_uses_tool_call_then_returns_cited_structured_result(self):
        case = load_case()
        case["scores"] = {"rf": 0.50, "pca": 3.0, "isolation_forest": 0.40}
        case["thresholds"] = {"rf": 0.65, "pca": 4.4, "isolation_forest": 0.42}
        case["review_thresholds"] = {"rf": 0.30, "pca": 2.0, "isolation_forest": 0.35}
        case["force_review"] = True
        case["observations"] = []
        public = ToolCallingAgent._public_case(case)
        self.assertFalse(public["candidate_window"])
        self.assertTrue(public["review_candidate"])
        tools = EvidenceTools(case)
        evidence = tools.execute("get_score_history", {"run_id": "run_017"})
        evidence_id = evidence["items"][-1]["evidence_id"]
        agent = ToolCallingAgent(api_key="test", model="test-model")
        replies = iter([
            {"choices": [{"message": {"tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "get_score_history", "arguments": '{"run_id":"run_017"}'
                }
            }]}}]},
            {"choices": [{"message": {"content": json.dumps({
                "run_id": "run_017", "decision_time": 245.0, "decision": "异常确认",
                "fault_type": "F3", "evidence_ids": [evidence_id], "reason": "历史分数显示异常持续上升。"
            }, ensure_ascii=False)}}]},
        ])
        agent._post = lambda _messages: next(replies)
        result = agent.run(case)
        self.assertEqual(result["decision"], "异常确认")
        self.assertIsNone(result["fallback_reason"])
        self.assertEqual(result["tool_calls"][0]["tool"], "get_score_history")
        self.assertEqual(result["prompt_version"], PROMPT_VERSION)
        self.assertEqual(json.loads(result["agent_response"]["content"])["fault_type"], "F3")

    def test_invalid_citation_is_repaired_once_with_real_ids_and_token_usage(self):
        case = load_case()
        agent = ToolCallingAgent(api_key="test", model="test-model")
        calls = []

        def fake_call(_case, tools, repair_context=None):
            evidence = tools.execute("get_score_history", {"run_id": "run_017"})
            evidence_id = evidence["items"][-1]["evidence_id"]
            calls.append(repair_context)
            if repair_context is None:
                return {
                    "run_id": "run_017", "decision_time": 245.0, "decision": "驳回",
                    "fault_type": "待确认", "evidence_ids": ["detector score 0.3"],
                    "reason": "证据显示正常。",
                }, {"content": "{}", "usage": {"requests": 3, "total_tokens": 300},
                    "api_models_seen": ["deepseek-flash"]}
            self.assertIn(evidence_id, [item["evidence_id"] for item in repair_context["available_evidence"]])
            self.assertIn("unknown evidence id", repair_context["validation_error"])
            return {
                "run_id": "run_017", "decision_time": "245.0", "decision": "驳回",
                "fault_type": "待确认", "evidence_ids": [evidence_id], "reason": "证据显示正常。",
            }, {"content": "{}", "usage": {"requests": 2, "total_tokens": 200},
                "api_models_seen": ["deepseek-flash"]}

        agent._call_model = fake_call
        result = agent.run(case)
        self.assertIsNone(result["fallback_reason"])
        self.assertTrue(result["repair_attempted"])
        self.assertTrue(result["repair_succeeded"])
        self.assertEqual(result["agent_response"]["usage"]["requests"], 5)
        self.assertEqual(result["agent_response"]["usage"]["total_tokens"], 500)
        self.assertEqual(len(calls), 2)

    def test_malformed_json_preserves_usage_for_the_single_repair(self):
        case = load_case()
        case["force_review"] = True
        agent = ToolCallingAgent(api_key="test", model="test-model")
        evidence_holder = {}

        def fake_post(messages):
            if len(messages) == 2:
                evidence = evidence_holder["tools"].execute(
                    "get_score_history", {"run_id": "run_017"}
                )
                evidence_holder["id"] = evidence["items"][-1]["evidence_id"]
                return {"model": "deepseek-flash", "usage": {"total_tokens": 10, "prompt_tokens": 8,
                        "completion_tokens": 2, "total_tokens": 10}, "choices": [{"message": {
                            "content": "not-json"}}]}
            if not evidence_holder.get("id"):
                evidence = evidence_holder["tools"].execute(
                    "get_score_history", {"run_id": "run_017"}
                )
                evidence_holder["id"] = evidence["items"][-1]["evidence_id"]
            return {"model": "deepseek-flash", "usage": {"prompt_tokens": 12,
                    "completion_tokens": 3, "total_tokens": 15}, "choices": [{"message": {
                        "content": json.dumps({
                            "run_id": "run_017", "decision_time": 245.0, "decision": "驳回",
                            "fault_type": "待确认", "evidence_ids": [evidence_holder["id"]],
                            "reason": "证据支持正常状态。",
                        }, ensure_ascii=False)}}]}

        original_call = agent._call_model

        def wrapped(case_arg, tools, repair_context=None):
            evidence_holder["tools"] = tools
            agent._post = fake_post
            return original_call(case_arg, tools, repair_context)

        agent._call_model = wrapped
        result = agent.run(case)
        self.assertIsNone(result["fallback_reason"])
        self.assertTrue(result["repair_succeeded"])
        self.assertEqual(result["agent_response"]["usage"]["requests"], 2)
        self.assertEqual(result["agent_response"]["usage"]["total_tokens"], 25)

    def test_insufficient_evidence_is_a_valid_abstention_not_a_rule_fallback(self):
        case = load_case()
        agent = ToolCallingAgent(api_key="test", model="test-model")
        replies = iter([
            {"choices": [{"message": {"tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "get_score_history", "arguments": '{"run_id":"run_017"}'
                }
            }]}}]},
            {"choices": [{"message": {"content": json.dumps({
                "run_id": "run_017", "decision_time": 245.0, "decision": "证据不足",
                "fault_type": "待确认", "evidence_ids": ["placeholder"], "reason": "模型间存在分歧，证据不足。"
            }, ensure_ascii=False)}}]},
        ])
        active_tools = {"value": None}
        def fake_post(messages):
            response = next(replies)
            if "tool_calls" in response["choices"][0]["message"]:
                return response
            # Resolve the citation to the real evidence created by the tool call.
            evidence_id = active_tools["value"].call_log[0]["result"]["items"][-1]["evidence_id"]
            answer = json.loads(response["choices"][0]["message"]["content"])
            answer["evidence_ids"] = [evidence_id]
            response["choices"][0]["message"]["content"] = json.dumps(answer, ensure_ascii=False)
            return response
        from cranfield_agent.tools import EvidenceTools
        original_execute = agent._call_model
        def fake_call(_case, tools):
            active_tools["value"] = tools
            agent._post = fake_post
            return original_execute(_case, tools)
        agent._call_model = fake_call
        result = agent.run(case)
        self.assertEqual(result["decision"], "证据不足")
        self.assertEqual(result["fault_type"], "待确认")
        self.assertIsNone(result["fallback_reason"])

    def test_repeated_tool_request_reuses_evidence_instead_of_falling_back(self):
        case = load_case()
        agent = ToolCallingAgent(api_key="test", model="test-model")
        calls = iter([
            {"choices": [{"message": {"tool_calls": [{
                "id": "call_1", "type": "function", "function": {
                    "name": "get_signal_context",
                    "arguments": '{"run_id":"run_017","channel":"PT401_pressure","lookback_s":30}'
                }
            }]}}]},
            {"choices": [{"message": {"tool_calls": [{
                "id": "call_2", "type": "function", "function": {
                    "name": "get_signal_context",
                    "arguments": '{"run_id":"run_017","channel":"PT401_pressure","lookback_s":30}'
                }
            }]}}]},
            {"choices": [{"message": {"content": "__FINAL__"}}]},
        ])
        active_tools = {"value": None}
        def fake_post(_messages):
            response = next(calls)
            if response["choices"][0]["message"].get("content") == "__FINAL__":
                evidence_id = active_tools["value"].call_log[0]["result"]["evidence_id"]
                response["choices"][0]["message"]["content"] = json.dumps({
                    "run_id": "run_017", "decision_time": 245.0, "decision": "驳回",
                    "fault_type": "待确认", "evidence_ids": [evidence_id], "reason": "信号变化不足以确认异常。"
                }, ensure_ascii=False)
            return response
        original = agent._call_model
        def wrapped(case_arg, tools):
            active_tools["value"] = tools
            agent._post = fake_post
            return original(case_arg, tools)
        agent._call_model = wrapped
        result = agent.run(case)
        self.assertEqual(result["decision"], "驳回")
        self.assertIsNone(result["fallback_reason"])
        self.assertEqual(len(result["tool_calls"]), 2)
        self.assertTrue(result["tool_calls"][1]["reused_existing_result"])

    def test_normal_window_skips_api_call(self):
        case = load_case()
        case["scores"] = {"rf": 0.1, "pca": 2.0, "isolation_forest": 0.2}
        agent = ToolCallingAgent(api_key="test", model="test-model")
        agent._post = lambda _messages: self.fail("API should not be called for a non-candidate window")
        result = agent.run(case)
        self.assertEqual(result["decision"], "驳回")
        self.assertIsNone(result["fallback_reason"])

    def test_model_prompt_projection_does_not_include_labels(self):
        case = load_case()
        case["ground_truth"] = "F6"
        public = ToolCallingAgent._public_case(case)
        self.assertNotIn("ground_truth", public)
        self.assertNotIn("F6", json.dumps(public))

    def test_replay_event_metrics_apply_two_positive_alarm_rule(self):
        truth = [0, 1, 1, 1, 0, 0]
        prediction = [False, True, True, False, False, False]
        rows = [{
            "run_id": "r1", "window_end_s": i * 5, "truth": y,
            "fixed_anomaly": p, "agent_anomaly": p,
        } for i, (y, p) in enumerate(zip(truth, prediction))]
        event = evaluate(rows)["event"]["agent"]
        self.assertEqual(event["true_events"], 1)
        self.assertEqual(event["alarm_events"], 1)
        self.assertEqual(event["matched_events"], 1)
        self.assertEqual(event["median_detection_delay_s"], 5.0)

    def test_repeated_alerts_inside_same_fault_are_not_normal_false_alarms(self):
        truth = [0, 1, 1, 1, 1, 1, 1, 0, 0]
        prediction = [False, True, True, False, False, True, True, False, False]
        rows = [{
            "run_id": "r1", "window_end_s": i * 5, "truth": y,
            "fixed_anomaly": p, "agent_anomaly": p,
        } for i, (y, p) in enumerate(zip(truth, prediction))]
        event = evaluate(rows)["event"]["agent"]
        self.assertEqual(event["alarm_events"], 2)
        self.assertEqual(event["matched_events"], 1)
        self.assertEqual(event["duplicate_alert_events"], 1)
        self.assertEqual(event["false_alarm_events"], 0)
        self.assertEqual(event["event_precision"], 0.5)
        self.assertEqual(event["event_precision_after_in_event_dedup"], 1.0)

    def test_direct_agent_confirmation_triggers_event_at_actual_decision_time(self):
        rows = [
            {"run_id": "r1", "window_end_s": i * 5, "truth": 1 if i >= 1 else 0,
             "fixed_anomaly": False, "agent_anomaly": i == 2, "agent_direct_alarm": i == 2}
            for i in range(5)
        ]
        metrics = evaluate(rows)["event"]["agent"]
        self.assertEqual(metrics["alarm_events"], 1)
        self.assertEqual(metrics["matched_events"], 1)
        self.assertEqual(metrics["median_detection_delay_s"], 5.0)


if __name__ == "__main__":
    unittest.main()
