"""Read-only, point-in-time evidence tools for one Cranfield window."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_score_history",
            "description": "Read detector scores and thresholds for this run in the preceding 120 seconds, including the current window. No future values are available.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_channel_evidence",
            "description": "Read channels ranked separately by PCA reconstruction-error score and by absolute deviation from the normal-fit baseline. Returns dimensionless statistical scores plus observed raw-signal summaries in engineering units; the scores do not carry the engineering unit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_signal_context",
            "description": "Read recent values and change summaries for up to five named channels in one call. Only observations at or before the current window are returned. Prefer one call with all channels selected from the residual evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string"},
                    "channel": {"type": "string"},
                    "channels": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5},
                    "lookback_s": {"type": "integer", "minimum": 5, "maximum": 120},
                },
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fault_candidates",
            "description": "Read the six-class model's ranked candidates and scores for the current window. These are predictions, not ground truth.",
            "parameters": {
                "type": "object",
                "properties": {"run_id": {"type": "string"}},
                "required": ["run_id"],
                "additionalProperties": False,
            },
        },
    },
]


class EvidenceTools:
    """Expose only current/past, prediction-side data for a single window."""

    def __init__(self, case: dict[str, Any]):
        self.case = case
        self.run_id = str(case["run_id"])
        self.cutoff = float(case["window_end_s"])
        self.observations = [
            row for row in case.get("observations", [])
            if self._finite_time(row.get("time_s")) and float(row["time_s"]) <= self.cutoff
        ]
        self.observations.sort(key=lambda row: float(row["time_s"]))
        self._by_id: dict[str, dict[str, Any]] = {}
        self.call_log: list[dict[str, Any]] = []

    @staticmethod
    def _finite_time(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def _evidence(self, tool: str, payload: dict[str, Any], at_s: float) -> dict[str, Any]:
        canonical = json.dumps(
            [self.run_id, tool, round(at_s, 6), payload], sort_keys=True, ensure_ascii=False
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        evidence_id = f"ev_{digest}"
        result = {"evidence_id": evidence_id, "run_id": self.run_id, "observed_at_s": at_s, **payload}
        self._by_id[evidence_id] = result
        return result

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if str(arguments.get("run_id", "")) != self.run_id:
            raise ValueError("run_id does not match the current anonymous run")
        method = {
            "get_score_history": self.get_score_history,
            "get_channel_evidence": self.get_channel_evidence,
            "get_signal_context": self.get_signal_context,
            "get_fault_candidates": self.get_fault_candidates,
        }.get(name)
        if method is None:
            raise ValueError("unknown evidence tool")
        result = method(arguments)
        self.call_log.append({"tool": name, "arguments": arguments, "result": result})
        return result

    def get_score_history(self, _args: dict[str, Any]) -> dict[str, Any]:
        start = self.cutoff - 120
        rows = [r for r in self.observations if start <= float(r["time_s"]) <= self.cutoff]
        if not rows and self.case.get("scores") is not None:
            rows = [{"time_s": self.cutoff, "scores": self.case["scores"], "thresholds": self.case.get("thresholds", {})}]
        rows = rows[-25:]
        evidence = [
            self._evidence(
                "get_score_history",
                {"scores": r.get("scores", {}), "thresholds": r.get("thresholds", {}),
                 "review_thresholds": r.get("review_thresholds", {})},
                float(r["time_s"]),
            )
            for r in rows
        ]
        return {"start_s": start, "end_s": self.cutoff, "items": evidence}

    def get_channel_evidence(self, args: dict[str, Any]) -> dict[str, Any]:
        top_k = max(1, min(10, int(args.get("top_k", 5))))
        row = self._current_observation()
        residuals = row.get("pca_residual_by_channel", self.case.get("pca_residual_by_channel", {}))
        deviations = row.get("standardized_deviation_by_channel", self.case.get("standardized_deviation_by_channel", {}))
        units = self.case.get("channel_units", {})
        channels = set(residuals) | set(deviations)
        by_residual = sorted(channels, key=lambda c: (-float(residuals.get(c, 0) or 0), c))
        by_deviation = sorted(channels, key=lambda c: (-abs(float(deviations.get(c, 0) or 0)), c))
        ranked = []
        # Both scores are dimensionless and have different distributions. Rank
        # them separately so large PCA scores cannot hide strong normal-z shifts.
        for sequence in (by_residual, by_deviation):
            for channel in sequence[: max(1, (top_k + 1) // 2)]:
                if channel not in ranked and len(ranked) < top_k:
                    ranked.append(channel)
        for channel in by_residual + by_deviation:
            if len(ranked) >= top_k:
                break
            if channel not in ranked:
                ranked.append(channel)
        payload = {
            "channels": [
                {
                    "channel": c,
                    "pca_reconstruction_error_score_dimensionless": residuals.get(c),
                    "normal_fit_z_score_dimensionless": deviations.get(c),
                    "raw_signal_measurement_unit": units.get(c),
                    "recent_raw_signal": self._raw_signal_summary(c, units.get(c)),
                }
                for c in ranked
            ]
        }
        # PT417 is not part of the 23 model inputs. Always expose it explicitly
        # rather than expecting the LLM to discover an otherwise invisible name.
        auxiliary = self._raw_signal_summary("two_inch_line_pressure", "MPa")
        if auxiliary is not None:
            payload["auxiliary_pressure_evidence"] = {
                "channel": "two_inch_line_pressure", "instrument": "PT417",
                "recent_raw_signal": auxiliary,
                "normal_fit_reference": self.case.get("auxiliary_pressure_reference"),
                "used_in_primary_detectors": False,
            }
        return self._evidence("get_channel_evidence", payload, self.cutoff)

    def _raw_signal_summary(self, channel: str, unit: str | None, lookback_s: int = 120) -> dict[str, Any] | None:
        start = self.cutoff - lookback_s
        values = []
        for row in self.case.get("signal_points", []):
            if not self._finite_time(row.get("time_s")):
                continue
            time_s = float(row["time_s"])
            item = row.get("channels", {}).get(channel)
            if start <= time_s <= self.cutoff and item is not None and self._finite_time(item.get("value")):
                values.append((time_s, float(item["value"])))
        if not values:
            return None
        values.sort()
        numeric = [value for _, value in values]
        mean = sum(numeric) / len(numeric)
        std = math.sqrt(sum((value - mean) ** 2 for value in numeric) / len(numeric))
        return {
            "lookback_seconds": lookback_s,
            "first": numeric[0],
            "last": numeric[-1],
            "delta": numeric[-1] - numeric[0],
            "minimum": min(numeric),
            "maximum": max(numeric),
            "range": max(numeric) - min(numeric),
            "standard_deviation": std,
            "sample_count": len(numeric),
            "measurement_unit": unit,
        }

    def get_signal_context(self, args: dict[str, Any]) -> dict[str, Any]:
        channels = args.get("channels")
        if channels is None:
            channels = [args["channel"]] if args.get("channel") else []
        channels = list(dict.fromkeys(str(channel) for channel in channels))[:5]
        if not channels:
            raise ValueError("provide channel or channels with at least one channel name")
        lookback = max(5, min(120, int(args.get("lookback_s", 30))))
        start = self.cutoff - lookback
        channel_results = []
        for channel in channels:
            samples = []
            for row in self.case.get("signal_points", []):
                if not self._finite_time(row.get("time_s")):
                    continue
                t = float(row["time_s"])
                if start <= t <= self.cutoff and channel in row.get("channels", {}):
                    item = row["channels"][channel]
                    samples.append({"time_s": t, "value": item.get("value"), "unit": item.get("unit")})
            samples.sort(key=lambda p: p["time_s"])
            values = [float(p["value"]) for p in samples if self._finite_time(p.get("value"))]
            item: dict[str, Any] = {"channel": channel, "samples": samples}
            if values:
                item["summary"] = {
                    "first": values[0], "last": values[-1], "delta": values[-1] - values[0],
                    "minimum": min(values), "maximum": max(values),
                    "sample_count": len(values),
                    "unit": next((p.get("unit") for p in samples if p.get("unit")), None),
                }
            channel_results.append(item)
        return self._evidence(
            "get_signal_context",
            {"channels": channel_results, "lookback_s": lookback},
            self.cutoff,
        )

    def get_fault_candidates(self, _args: dict[str, Any]) -> dict[str, Any]:
        row = self._current_observation()
        candidates = row.get("fault_candidates", self.case.get("fault_candidates", []))
        payload = {"candidates": candidates[:6]}
        if self.case.get("operating_state"):
            payload["operating_state"] = self.case["operating_state"]
        return self._evidence("get_fault_candidates", payload, self.cutoff)

    def _current_observation(self) -> dict[str, Any]:
        for row in reversed(self.observations):
            if float(row["time_s"]) == self.cutoff:
                return row
        return self.case

    def cites_pressure_measurement(self, evidence_ids: list[str]) -> bool:
        for evidence_id in evidence_ids:
            item = self._by_id[evidence_id]
            if item.get("auxiliary_pressure_evidence", {}).get("recent_raw_signal"):
                return True
            for channel in item.get("channels", []):
                if channel.get("channel") == "two_inch_line_pressure" and channel.get("summary", {}).get("sample_count", 0):
                    return True
        return False

    def supports_alternative(self, ids, fault):
        channels = {
            "F1": {"air_input_flow", "air_delivery_pressure"},
            "F2": {"water_input_flow"}, "F3": {"vc404_differential_pressure", "top_separator_pressure"},
            "F4": {"water_input_flow", "air_input_flow", "top_separator_output_flow"},
            "F5": {"riser_top_flow", "riser_top_density"},
        }
        first_choice = False
        raw_departure = False
        for key in ids:
            item = self._by_id[key]
            candidates = item.get("candidates") or []
            if candidates and candidates[0].get("fault_type") == fault:
                first_choice = True
            for channel in item.get("channels", []):
                z = channel.get("normal_fit_z_score_dimensionless")
                if (channel["channel"] in channels.get(fault, set()) and channel.get("recent_raw_signal")
                        and self._finite_time(z) and abs(float(z)) >= 3):
                    raw_departure = True
        return first_choice and raw_departure

    def observed_facts(self, ids):
        """Render cited observations directly, keeping free-form interpretation in the audit log."""
        facts = []
        for key in dict.fromkeys(ids):
            item = self._by_id[key]
            parts = []
            for name, value in item.get("scores", {}).items():
                parts.append(f"{name} 得分 {value:.4g}")
            for channel in item.get("channels", []):
                raw = channel.get("recent_raw_signal") or channel.get("summary")
                if raw:
                    unit = raw.get("measurement_unit") or raw.get("unit") or ""
                    parts.append(f"{channel['channel']} 末值 {raw['last']:.4g} {unit}")
                z = channel.get("normal_fit_z_score_dimensionless")
                if self._finite_time(z):
                    parts.append(f"{channel['channel']} z={z:.3g}")
            pressure = item.get("auxiliary_pressure_evidence", {}).get("recent_raw_signal")
            if pressure:
                parts.append(f"PT417 末值 {pressure['last']:.4g} MPa")
            for candidate in item.get("candidates", []):
                parts.append(f"{candidate['fault_type']} 分类得分 {candidate['score']:.3g}")
            facts.append(f"{item['observed_at_s']:g} 秒 [{key}] " + ("，".join(parts) or "无有效观测"))
        return facts

    def validate_citations(self, evidence_ids: list[str]) -> tuple[bool, str | None]:
        for evidence_id in evidence_ids:
            item = self._by_id.get(evidence_id)
            if item is None:
                return False, f"unknown evidence id: {evidence_id}"
            if item["run_id"] != self.run_id or float(item["observed_at_s"]) > self.cutoff:
                return False, f"evidence is outside the current run/time: {evidence_id}"
        return True, None
