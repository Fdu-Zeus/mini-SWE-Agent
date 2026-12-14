"""Read-only evidence inspection. Executes only our fixed reader, never model-generated commands."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from minisweagent.evidence.core import ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter, words
from minisweagent.evidence.model import SNAPSHOT_SCRIPT
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--issue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Output exists; preserve prior inspection")
    issue = args.issue.read_text(encoding="utf-8")
    reader = SNAPSHOT_SCRIPT.replace("ISSUE_TERMS", repr(sorted(words(issue))))
    result = subprocess.run([sys.executable, "-c", reader], cwd=args.repo.resolve(), capture_output=True,
                            text=True, check=True, timeout=60)
    files = json.loads(result.stdout)
    messages = [{"role": "system", "content": "Read-only inspection; no model call is made."},
                {"role": "user", "content": issue}]
    candidates = EvidenceExtractor().extract(issue, messages, files)
    _, report = ContextSelector(SelectionConfig(), TokenCounter()).select(messages, candidates, [BASH_TOOL], issue=issue)
    report.update(kind="read_only_repository_inspection", scanned_python_files=len(files),
                  limitations="No LLM decision, command action, repair or benchmark evaluation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"kind": report["kind"], "scanned_python_files": len(files),
                      "candidates": len(candidates), "selected": len(report["selected"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
