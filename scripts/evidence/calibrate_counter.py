"""Compare request estimates with observed server usage; never invent missing samples."""

import argparse
import json
from pathlib import Path
from statistics import median


def calibrate(data: dict) -> dict:
    records = data.get("context_selection", {}).get("records", [])
    pairs = [(record["input_estimate"], record.get("usage", {}).get("prompt_tokens")) for record in records
             if isinstance(record.get("input_estimate"), (int, float)) and record["input_estimate"] > 0
             and isinstance(record.get("usage", {}).get("prompt_tokens"), (int, float))]
    if not pairs:
        return {"status": "NO_OBSERVED_USAGE", "samples": 0,
                "counter": data.get("context_selection", {}).get("counter"),
                "conclusion": "No calibration or accuracy claim can be made"}
    ratios = [actual / estimate for estimate, actual in pairs]
    return {"status": "OBSERVED_USAGE_ANALYSIS", "samples": len(pairs),
            "counter": data.get("context_selection", {}).get("counter"),
            "underestimated_requests": sum(actual > estimate for estimate, actual in pairs),
            "max_actual_over_estimate": max(ratios), "median_actual_over_estimate": median(ratios),
            "observed_prompt_tokens": sum(actual for _, actual in pairs),
            "estimated_prompt_tokens": sum(estimate for estimate, _ in pairs),
            "conclusion": "Observed samples only; this does not prove exact counting or bound future requests"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = calibrate(json.loads(args.trajectory.read_text(encoding="utf-8")))
    if args.output:
        if args.output.exists():
            raise SystemExit("Output exists; preserve prior calibration")
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
