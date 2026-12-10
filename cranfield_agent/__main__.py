from __future__ import annotations

import argparse
import json
import sys

from .agent import ToolCallingAgent, fixed_rule


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay one Cranfield anomaly window through the tool-calling agent")
    parser.add_argument("--input", required=True, help="JSON window record following the documented contract")
    parser.add_argument("--output", help="Write result JSON to this file; stdout by default")
    parser.add_argument("--offline", action="store_true", help="Run the deterministic two-of-three detector baseline")
    args = parser.parse_args()
    try:
        with open(args.input, encoding="utf-8") as source:
            case = json.load(source)
        if not isinstance(case, dict) or not case.get("run_id") or "window_end_s" not in case:
            raise ValueError("input must contain run_id and window_end_s")
        if args.offline:
            result = fixed_rule(case)
            result.update({"model": None, "tool_calls": [], "fallback_reason": "offline baseline requested", "elapsed_ms": 0.0})
        else:
            result = ToolCallingAgent().run(case)
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as target:
                target.write(rendered + "\n")
        else:
            print(rendered)
        return 0
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
