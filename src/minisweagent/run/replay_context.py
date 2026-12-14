"""Replay context-selection strategies without model calls, Docker or command execution."""

import argparse
import csv
import json
from pathlib import Path

from minisweagent.evidence.core import SelectionConfig, TokenCounter
from minisweagent.evidence.replay import replay_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows", nargs="+", type=int, default=[4096, 8192, 16384])
    parser.add_argument("--evidence-budget", type=int, default=2048)
    parser.add_argument("--output-reserve", type=int, default=512)
    parser.add_argument("--safety-margin", type=int, default=256)
    parser.add_argument("--max-total-tokens", type=int, default=200000)
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--template-kwargs", default="{}")
    parser.add_argument("--write-contexts", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output already exists; preserve previous replay results")
    config = SelectionConfig(evidence_budget=args.evidence_budget, output_reserve=args.output_reserve,
                             safety_margin=args.safety_margin, max_total_tokens=args.max_total_tokens)
    counter = TokenCounter(args.tokenizer or None, template_kwargs=json.loads(args.template_kwargs))
    report = replay_trajectory(json.loads(args.trajectory.read_text(encoding="utf-8")), args.windows,
                               config=config, counter=counter, write_contexts=args.write_contexts)
    args.output.mkdir(parents=True)
    (args.output / "replay.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["summaries"][0]))
        writer.writeheader()
        writer.writerows(report["summaries"])
    print(json.dumps({"kind": report["kind"], "counter": report["counter"],
                      "output": str(args.output), "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
