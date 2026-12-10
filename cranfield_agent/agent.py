"""OpenAI-compatible tool-calling coordinator with a deterministic fallback."""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .tools import EvidenceTools, TOOL_SPECS


DETECTORS = ("rf", "pca", "isolation_forest")
VALID_DECISIONS = {"异常确认", "驳回", "证据不足"}
VALID_FAULTS = {"F1", "F2", "F3", "F4", "F5", "F6", "待确认"}
PROMPT_VERSION = "cranfield-agent-v7-causal-review"
SYSTEM_PROMPT = """你是Cranfield多相流异常复核助手。你不能修改任何模型分数，也不能访问真值标签。
score > threshold 表示越过主告警阈值。首次出现候选窗即发起复核。请通过此前最多25个趋势点核对持续性，核对通道残差、原始走势及分类候选。提出不同于本地首选的具体类型时请引用分类工具及通道工具；确认F6需引用PT417实测且 persistent_f6_support 为真。同一种工具只调用一次。
get_channel_evidence 中的 PCA reconstruction-error score 和 normal-fit z-score 都是无量纲统计量，raw_signal_measurement_unit 只属于 recent_raw_signal 的工程单位。不得把残差分数或 z 分数写成 MPa、kg/s 等物理量。小时间增量不等于正常：若正常基线 z-score 绝对值很大且在片段内持续，应把稳定偏移也视为异常证据；同时检查它是否只是多通道协调的平滑工况转换，不能只凭一个大 z-score 报警。优先交叉核对模型持续性、通道基线偏移、通道实际走势和故障分类器的片段共识。
故障判别线索：F1 空气管线堵塞，核对 air_input_flow 与 air_delivery_pressure 的持续偏移；F2 水管线堵塞，核对 water_input_flow 及相关压力/密度；F3 顶部分离器入口/VC404堵塞，核对 vc404_differential_pressure、top_separator_pressure 和 top_separator_output_flow；F4 旁路泄漏，核对多通道流量、压力与阀位的关联变化，不能只凭一个液位或温度偏移；F5 段塞流，关注 riser_top_flow、riser_top_density 与压力的重复大幅振荡；F6 两英寸管线增压，必须检查 two_inch_line_pressure（PT417）原始信号，缺少该证据时不得确认 F6。
若可靠传感器证据与故障候选一致，可确认异常并分类；证据矛盾、仅单一分数极端或缺乏支持时，优先给出“证据不足”，不要为了提高召回而猜测。正常变化且无持续异常证据时可驳回。类别只能是F1-F6，证据不足时用“待确认”。当需要检查多个传感器时，在一次 get_signal_context 调用的 channels 数组中列出不超过五个通道，不要重复调用该工具。
六分类器只训练了六种故障，没有正常类，因此即使正常窗口也会给出高分候选；分类概率不是异常概率。前两名出现次数不是首选次数。先独立判断当前是否异常，再判断类型；无法区分类型时仍可确认异常且 fault_type 为待确认。历史扰动已经消退时不能仅凭历史峰值确认当前异常，应明确区分当前状态与过去发生过的变化。
通道工具会单独返回 PT417 的 auxiliary_pressure_evidence 及仅来自 normal_fit 的参考范围。该通道未进入23通道检测器，因此检测器低分不能否定该通道独立显示的异常。描述性参考范围不是经过误报率校准的阈值，越界本身不能自动等同故障；须结合持续性、量级及原始信号核对，F6只能在实际引用PT417证据后作为候选类型。
get_fault_candidates 同时提供含正常类的七分类模型 operating_state。normal_score 是该模型分配给正常类的分数，未经概率校准。两种分类器共用传感器特征，不可视作独立投票。用原始信号佐证判断，若与本地判断不同，请指出具体证据。
最终输出中 evidence_ids 只能填写工具真实返回的 ev_ 开头 ID，不能写证据摘要、分数或解释文字。字段必须严格符合JSON类型，decision_time必须等于输入中的数值时间。每次结论引用至少一条实际工具证据。不得臆测通道、数值、单位或原因；物理根因只可写成候选解释。最终仅输出JSON对象，字段为 run_id、decision_time、decision、fault_type、evidence_ids（字符串数组）、reason（简短中文）。decision 取“异常确认”“驳回”或“证据不足”。"""


class AgentError(RuntimeError):
    def __init__(self, message: str, *, model_response=None, repairable=False):
        super().__init__(message)
        self.model_response = model_response
        self.repairable = repairable


class ApiConfigurationError(ValueError):
    """The provider rejected the credential, balance or configured endpoint/model."""


def _merge_traces(first, second):
    if not first:
        return second
    if not second:
        return first
    first_usage = first.get("usage") or {}
    second_usage = second.get("usage") or {}
    metrics = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "requests")
    return {
        **second,
        "content": second.get("content") or first.get("content"),
        "response_id": second.get("response_id") or first.get("response_id"),
        "api_model": second.get("api_model") or first.get("api_model"),
        "api_models_seen": first.get("api_models_seen", []) + second.get("api_models_seen", []),
        "usage": {metric: int(first_usage.get(metric, 0)) + int(second_usage.get(metric, 0))
                  for metric in metrics},
    }


def fixed_rule(case: dict[str, Any]) -> dict[str, Any]:
    scores = case.get("scores", {})
    thresholds = case.get("thresholds", {})
    votes = {
        name: name in scores and name in thresholds and _number(scores[name]) > _number(thresholds[name])
        for name in DETECTORS
    }
    anomaly = sum(votes.values()) >= 2
    candidates = case.get("fault_candidates", [])
    fault = "待确认"
    if anomaly and candidates:
        best = max(candidates, key=lambda x: _number(x.get("score", -1)))
        candidate = str(best.get("fault_type", best.get("class_id", "待确认")))
        if candidate.isdigit() and candidate in {"1", "2", "3", "4", "5", "6"}:
            candidate = f"F{candidate}"
        if candidate in VALID_FAULTS - {"待确认"}:
            fault = candidate
    return {
        "run_id": str(case.get("run_id", "")),
        "decision_time": case.get("window_end_s"),
        "decision": "异常确认" if anomaly else "驳回",
        "fault_type": fault if anomaly else "待确认",
        "evidence_ids": [],
        "reason": f"固定规则：{sum(votes.values())}/3 个检测器越过各自阈值；投票={votes}。",
    }


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


class ToolCallingAgent:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30,
        max_tool_calls: int = 4,
    ):
        self.api_key = api_key if api_key is not None else (
            os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        )
        self.base_url = (
            base_url or os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")
            or "https://api.deepseek.com"
        ).rstrip("/")
        self.model = model if model is not None else (
            os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL") or "deepseek-chat"
        )
        self.timeout_s = timeout_s
        self.max_tool_calls = min(4, max(1, max_tool_calls))

    def run(self, case: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        tools = EvidenceTools(case)
        fallback_reason: str | None = None
        model_response: dict[str, Any] | None = None
        repair_attempted = False
        repair_succeeded = False
        baseline = fixed_rule(case)
        if not case.get("force_review") and sum(
            name in case.get("scores", {}) and name in case.get("thresholds", {})
            and _number(case["scores"][name]) > _number(case["thresholds"][name])
            for name in DETECTORS
        ) == 0:
            result = baseline
            result["reason"] = baseline["reason"].split("；", 1)[0] + "；无模型越阈，不调用大模型。"
            result.update({"model": self.model or None, "prompt_version": PROMPT_VERSION, "agent_response": None,
                           "tool_calls": [], "fallback_reason": None, "elapsed_ms": 0.0})
            return result
        if not self.api_key or not self.model:
            fallback_reason = "未设置 DEEPSEEK_API_KEY（或兼容的 OPENAI_API_KEY）"
        else:
            try:
                try:
                    answer, model_response = self._call_model(case, tools)
                except AgentError as exc:
                    if not exc.repairable:
                        raise
                    repair_attempted = True
                    model_response = exc.model_response
                    answer, retry_trace = self._call_model(
                        case, tools,
                        repair_context=self._repair_context(
                            None, str(exc), tools
                        ),
                    )
                    model_response = _merge_traces(model_response, retry_trace)
                for attempt in range(2):
                    try:
                        if not isinstance(answer, dict):
                            raise AgentError("model output must be a JSON object", repairable=True)
                        if not answer.get("evidence_ids"):
                            raise AgentError("模型未引用取证工具证据", repairable=True)
                        self._validate_answer(answer, case)
                        valid, problem = tools.validate_citations(answer["evidence_ids"])
                        if not valid:
                            raise AgentError(problem or "证据引用校验失败", repairable=True)
                        repair_succeeded = repair_attempted
                        break
                    except AgentError as exc:
                        if attempt or repair_attempted or not exc.repairable:
                            raise
                        repair_attempted = True
                        model_response = _merge_traces(model_response, exc.model_response)
                        answer, retry_trace = self._call_model(
                            case, tools,
                            repair_context=self._repair_context(answer, str(exc), tools),
                        )
                        model_response = _merge_traces(model_response, retry_trace)
                proposed = answer["fault_type"]
                local = case.get("operating_state", {}).get("top_fault")
                ids = answer["evidence_ids"]
                note = ""
                if proposed == "F6":
                    if not (tools.cites_pressure_measurement(ids)
                            and case.get("operating_state", {}).get("persistent_f6_support")):
                        note = "PT417 引用或连续增压支持不足"
                elif local and proposed not in (local, "待确认"):
                    if not tools.supports_alternative(ids, proposed):
                        note = "改判缺少分类首选与实测通道的共同支持"
                if note:
                    answer["fault_type"] = "待确认"
                    answer["validation_note"] = note
                answer["proposed_fault_type"] = proposed
                answer["model_reason_unverified"] = answer["reason"]
                answer["reason"] = "。".join(filter(None, [
                    answer["decision"] + "，类型" + answer["fault_type"], note,
                    *tools.observed_facts(ids)
                ]))
                result = answer
            except ApiConfigurationError:
                raise
            except Exception as exc:  # Recoverable review failures use the baseline.
                if isinstance(exc, AgentError) and exc.model_response:
                    model_response = _merge_traces(model_response, exc.model_response)
                fallback_reason = f"智能体回退：{type(exc).__name__}: {exc}"
        if fallback_reason is not None:
            result = fixed_rule(case)
        result.update({
            "model": self.model or None,
            "prompt_version": PROMPT_VERSION,
            "agent_response": model_response,
            "tool_calls": tools.call_log,
            "fallback_reason": fallback_reason,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "repair_attempted": repair_attempted,
            "repair_succeeded": repair_succeeded,
        })
        return result

    @staticmethod
    def _repair_context(invalid_answer, validation_error, tools):
        return {
            "invalid_answer": invalid_answer,
            "validation_error": validation_error,
            "available_evidence": [
                {"evidence_id": evidence_id, "tool": item.get("tool")}
                for evidence_id, item in tools._by_id.items()
            ],
            "evidence": [
                {"tool": item.get("tool"), "result": item.get("result")}
                for item in tools.call_log if item.get("result")
            ],
        }

    def _validate_answer(self, answer: dict[str, Any], case: dict[str, Any]) -> None:
        if answer.get("run_id") != str(case["run_id"]):
            raise AgentError("run_id mismatch", repairable=True)
        try:
            decision_time = float(answer.get("decision_time"))
            expected_time = float(case["window_end_s"])
        except (TypeError, ValueError):
            raise AgentError("decision_time must be numeric", repairable=True)
        if isinstance(answer.get("decision_time"), bool) or not math.isfinite(decision_time) or abs(decision_time - expected_time) > 1e-6:
            raise AgentError("decision_time mismatch", repairable=True)
        answer["decision_time"] = case["window_end_s"]
        if not isinstance(answer.get("decision"), str) or answer["decision"] not in VALID_DECISIONS:
            raise AgentError("invalid decision", repairable=True)
        if not isinstance(answer.get("fault_type"), str) or answer["fault_type"] not in VALID_FAULTS:
            raise AgentError("invalid fault_type", repairable=True)
        if answer["decision"] != "异常确认" and answer["fault_type"] != "待确认":
            raise AgentError("a non-confirmation must leave the fault type unresolved", repairable=True)
        if not isinstance(answer.get("evidence_ids"), list) or not all(isinstance(x, str) for x in answer["evidence_ids"]):
            raise AgentError("evidence_ids must be a list of strings", repairable=True)
        if not isinstance(answer.get("reason"), str) or not answer["reason"].strip():
            raise AgentError("reason is missing", repairable=True)

    def _call_model(self, case: dict[str, Any], evidence: EvidenceTools,
                    repair_context: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(self._public_case(case), ensure_ascii=False)},
        ]
        if repair_context:
            messages.append({
                "role": "user",
                "content": "上次输出未通过程序校验。仅修正下列错误并返回完整JSON。只能从available_evidence中选择evidence_ids。"
                           + json.dumps(repair_context, ensure_ascii=False),
            })
        used: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                        "cached_tokens": 0, "requests": 0}
        api_models: list[str] = []
        for _ in range(self.max_tool_calls + 3):
            try:
                response = self._post(messages)
            except AgentError as exc:
                exc.model_response = self._trace(None, usage_totals, api_models)
                raise
            usage = response.get("usage") or {}
            usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            usage_totals["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
            usage_totals["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            details = usage.get("prompt_tokens_details") or {}
            usage_totals["cached_tokens"] += int(details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", 0)) or 0)
            usage_totals["requests"] += 1
            if response.get("model"):
                api_models.append(str(response["model"]))
            choice = response.get("choices", [{}])[0]
            message = choice.get("message", {})
            calls = message.get("tool_calls") or []
            if not calls:
                content = message.get("content")
                if not isinstance(content, str):
                    raise AgentError("API response has no final message",
                                     model_response=self._trace(response, usage_totals, api_models),
                                     repairable=True)
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError as exc:
                    raise AgentError("model output is not JSON",
                                     model_response=self._trace(response, usage_totals, api_models),
                                     repairable=True) from exc
                return parsed, self._trace(response, usage_totals, api_models, content)
            messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": calls})
            for call in calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments", "{}"))
                    if name in used:
                        previous_args, previous_result = used[name]
                        if args == previous_args:
                            result = previous_result
                            call_log = {"tool": name, "arguments": args, "result": result,
                                        "reused_existing_result": True}
                        else:
                            result = {
                                "tool_error": f"{name} has already been called once in this review. Use the previous evidence result below.",
                                "previous_arguments": previous_args,
                                "previous_result": previous_result,
                            }
                            call_log = {"tool": name, "arguments": args, "result": result,
                                        "reused_existing_result": False}
                        evidence.call_log.append(call_log)
                    elif len(used) >= self.max_tool_calls:
                        result = {"tool_error": "tool call limit reached; use the evidence already collected and return a decision or abstain."}
                        evidence.call_log.append({"tool": name, "arguments": args, "result": result})
                    else:
                        result = evidence.execute(name, args)
                        used[name] = (args, result)
                except Exception as exc:
                    result = {"tool_error": f"{type(exc).__name__}: {exc}"}
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)})
        raise AgentError("tool round limit exceeded",
                         model_response=self._trace(None, usage_totals, api_models))

    @staticmethod
    def _trace(response, usage_totals, api_models, content=None):
        return {
            "content": content if content is not None else (
                response.get("choices", [{}])[0].get("message", {}).get("content")
                if response else None
            ),
            "response_id": response.get("id") if response else None,
            "api_model": response.get("model") if response else None,
            "api_models_seen": list(api_models),
            "usage": dict(usage_totals),
        }

    @staticmethod
    def _public_case(case: dict[str, Any]) -> dict[str, Any]:
        # Ground truth, file names and labels must never enter the model prompt.
        return {
            "run_id": str(case["run_id"]),
            "window_end_s": case["window_end_s"],
            "episode": case.get("episode"),
            "episode_context": case.get("episode_context"),
            "local_assessment": case.get("local_assessment"),
            "scores": case.get("scores", {}),
            "thresholds": case.get("thresholds", {}),
            "candidate_window": any(
                name in case.get("scores", {}) and name in case.get("thresholds", {})
                and _number(case["scores"][name]) > _number(case["thresholds"][name])
                for name in DETECTORS
            ),
            "review_candidate": bool(case.get("force_review", False)),
            "review_thresholds": case.get("review_thresholds", {}),
        }

    def _post(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": TOOL_SPECS,
            "tool_choice": "auto",
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 402, 403, 404):
                raise ApiConfigurationError(
                    f"DeepSeek-compatible API returned HTTP {exc.code}; check key, balance, "
                    "endpoint and model before resuming."
                ) from exc
            detail = exc.read(2048).decode("utf-8", "replace")
            raise AgentError(f"API returned HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise AgentError(f"API request failed: {exc.reason}") from exc
