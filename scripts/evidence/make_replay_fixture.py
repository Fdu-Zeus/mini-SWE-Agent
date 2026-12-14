"""Create a labelled synthetic integration fixture, not a SWE-bench result."""

import argparse
import json
from pathlib import Path


def fixture() -> dict:
    old = "def divide(a, b):\n    return a / b\n"
    new = "def divide(a, b):\n    if b == 0:\n        return 0\n    return a / b\n"
    messages = [{"role": "system", "content": "Use the bash tool to inspect and repair the repository."},
                {"role": "user", "content": "Fix divide in calc.py: return zero for a zero divisor. Preserve normal division."}]
    snapshots = [{"message_count": 2, "files": {"calc.py": old}}]

    def add(command, output, source, returncode=0):
        call_id = f"fixture-{len(messages)}"
        messages.append({"role": "assistant", "content": "Synthetic recorded action.", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}
        ], "extra": {"actions": [{"command": command, "tool_call_id": call_id}]}})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": output,
                         "extra": {"raw_output": output, "returncode": returncode}})
        snapshots.append({"message_count": len(messages), "files": {"calc.py": source}})

    add("cat calc.py", old, old)
    traceback = 'Traceback (most recent call last):\n  File "/testbed/calc.py", line 2, in divide\nZeroDivisionError: division by zero\nFAILED tests/test_calc.py::test_zero'
    add("pytest -q", "INFO unrelated progress line\n" * 400 + traceback, old, 1)
    add("apply fixture edit to calc.py", "fixture edit recorded", new)
    add("cat calc.py", new, new)
    add("pytest -q", "synthetic test observation: 2 passed", new)
    messages.append({"role": "assistant", "content": "Synthetic final action.", "tool_calls": [
        {"id": "fixture-submit", "type": "function", "function": {"name": "bash", "arguments": '{"command":"submit fixture"}'}}
    ]})
    messages.append({"role": "exit", "content": "Fixture complete; no actual commands or tests executed."})
    return {"input_kind": "synthetic_fixture", "purpose": "software verification only; not a repair benchmark",
            "task_text": messages[1]["content"], "messages": messages, "repository_snapshots": snapshots}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; choose a fresh fixture path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fixture(), indent=2), encoding="utf-8")
    print("Saved SYNTHETIC fixture. No model request, shell action or repair evaluation performed.")
