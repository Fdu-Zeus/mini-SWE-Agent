"""Observed process state; no hidden tests, model assertions or automatic submissions."""

import ast
import hashlib
import json
import re
import shlex
import time
from dataclasses import asdict, dataclass, field


def operation(command: str) -> dict:
    test = bool(re.search(r"\b(?:pytest|unittest|nosetests)\b|\bassert\b", command))
    read = bool(re.match(r"\s*(?:cat|sed|grep|rg|head|tail|find|ls)\b", command))
    kind = "test" if test else "read" if read else "execute"
    normalized = command.strip()
    if read:
        normalized = re.sub(r"\s*\|\s*(?:head|tail)(?:\s+-\w+)?(?:\s+\d+)?\s*$", "", normalized)
    try:
        parts = shlex.split(normalized)
    except ValueError:
        parts = [normalized]
    if parts and parts[0] in {"rg", "grep"}:
        parts[0] = "search"
        parts = [p for p in parts if p not in {"-n", "-H", "--line-number", "--no-heading", "--color=never"}]
    simple_pytest = bool(parts and (parts[0] == "pytest" or
        len(parts) >= 3 and "python" in parts[0] and parts[1:3] == ["-m", "pytest"]))
    if simple_pytest:
        parts = parts[parts.index("pytest"):]
        parts = [p for p in parts if p not in {"-q", "-v", "-vv", "-s", "-rA", "--disable-warnings"}]
    # AST normalization retains literals and input conditions, unlike keyword-only similarity.
    if "-c" in parts and parts and "python" in parts[0]:
        at = parts.index("-c") + 1
        if at < len(parts):
            try:
                parts[at] = ast.dump(ast.parse(parts[at]), include_attributes=False)
            except SyntaxError:
                pass
    targets = sorted(set(re.findall(r"(?:[\w.-]+/)*[\w.-]+\.py(?:::[\w\[\].-]+)*", command)))
    return {"purpose": kind, "normalized": json.dumps(parts), "targets": targets,
            "assertion_observed": bool(re.search(r"\bassert\b", command))}


def feedback(command: str, output: str, returncode: int | None) -> dict:
    op = operation(command)
    traceback = bool(re.search(r"(?m)^Traceback \(most recent call last\):", output))
    failed = bool(re.search(r"(?m)^FAILED |\b\d+ failed\b|\b\d+ errors?\b", output))
    no_tests = bool(re.search(r"(?i)no tests ran|collected 0 items|not found:.*\.py|file or directory not found", output))
    passed = bool(re.search(r"\b[1-9]\d* passed\b|(?m:^OK$)", output))
    if op["purpose"] == "read" and returncode == 0:
        status = "observation_only"
    elif op["purpose"] == "read" and returncode == 1 and re.match(r"\s*(?:grep|rg)\b", command):
        status = "read_no_match"
    elif no_tests:
        status = "invalid_test_selection"
    elif returncode not in (0, None) or traceback or failed:
        status = "failure"
    elif op["purpose"] == "test" and passed:
        status = "verified_pass"
    elif op["assertion_observed"] and returncode == 0:
        status = "assertion_pass"
    else:
        status = "observation_only"
    information = output
    if op["purpose"] == "test" and re.search(r"\bpytest\b", command):
        information = re.sub(r"(?m)(\b(?:passed|failed|skipped|errors?|xfailed|xpassed|no tests ran)[^\n]*?\bin )\d+(?:\.\d+)?s\b",
                             r"\1<DURATION>", information)
    return op | {"status": status, "traceback": traceback, "returncode": returncode,
                 "information_sha256": hashlib.sha256(information.encode()).hexdigest(),
                 "test_count_verified": passed, "output_sha256": hashlib.sha256(output.encode()).hexdigest(),
                 "summary": "\n".join(output.splitlines()[-6:])[-1200:],
                 "caution": "Printed values / unconsumed generators are not a passing test" if status == "observation_only" else ""}


@dataclass
class ProgressLedger:
    events: list[dict] = field(default_factory=list)
    modified: dict = field(default_factory=dict)
    revision: str = ""
    no_progress_rounds: int = 0
    repeated_operations: int = 0
    unresolved: dict = field(default_factory=dict)
    resolved: list[dict] = field(default_factory=list)
    invalid_tests: list[dict] = field(default_factory=list)
    unverified_checks: dict = field(default_factory=dict)
    started: float = field(default_factory=time.monotonic)

    def observe(self, command: str, result: dict, before: dict, after: dict):
        event = feedback(command, result.get("output", ""), result.get("returncode"))
        revision = before["revision"]
        event.update(round=len(self.events), command=command, revision=revision,
                     after_revision=after["revision"], changed_during_command=revision != after["revision"])
        identity = (event["purpose"], event["normalized"], revision)
        prior = [e for e in self.events if (e["purpose"], e["normalized"], e["revision"]) == identity]
        event["repeat_same_version"] = bool(prior)
        event["new_output"] = not any(e.get("information_sha256", e["output_sha256"]) == event["information_sha256"] for e in prior)
        # Changed code always permits a necessary rerun; new failing output is progress too.
        novel = revision != after["revision"] or not prior or event["new_output"]
        self.no_progress_rounds = 0 if novel else self.no_progress_rounds + 1
        self.repeated_operations += bool(prior) and not event["new_output"]
        key = event["normalized"]
        if event["status"] == "failure":
            self.unresolved[key] = event
        elif event["status"] in {"verified_pass", "assertion_pass"} and key in self.unresolved:
            self.resolved.append({"failure": self.unresolved.pop(key), "verification": event})
        elif event["status"] == "invalid_test_selection":
            self.invalid_tests.append(event)
        elif event["status"] == "observation_only" and "python" in command and ("print(" in command or ".infer(" in command) and result.get("output", "").strip() and not re.search(r"read_text|\.read\(", command):
            self.unverified_checks[key] = event
        self.events.append(event)
        self.revision, self.modified = after["revision"], after["modified"]
        result.setdefault("extra", {})["progress_observation"] = event

    def render(self, *, token_remaining: int, calls_remaining: int, seconds_remaining: float, recovery: bool) -> str:
        current_tests = [e for e in self.events if e["revision"] == self.revision and
                         not e["changed_during_command"] and e["status"] in {"verified_pass", "assertion_pass"}]
        failures = [e for e in self.unresolved.values() if e["revision"] == self.revision]
        data = {"revision": self.revision, "modified_files": self.modified,
                "recent_operations": [{k: e[k] for k in ("round", "command", "revision", "status", "summary")}
                                      for e in self.events[-4:]],
                "current_version_verified_tests": [e["command"] for e in current_tests[-4:]],
                "unresolved_current_failures": [e["summary"] for e in failures[-4:]],
                "historical_unresolved_requiring_recheck": [e["command"] for e in self.unresolved.values()
                                                           if e["revision"] != self.revision][-4:],
                "invalid_tests": [e["summary"] for e in self.invalid_tests[-2:]],
                "counterexamples": "Only explicit failing commands/assertions are tracked; printed values need interpretation.",
                "remaining": {"tokens": token_remaining, "calls": calls_remaining, "seconds": round(seconds_remaining)},
                "no_progress_rounds": self.no_progress_rounds,
                "submission_conditions": "Partial public checks only; no hidden-evaluation success is known."}
        if recovery and (self.no_progress_rounds >= 3 or calls_remaining <= 3 or token_remaining < 12000 or seconds_remaining < 120):
            data["next_action_hint"] = ("Review unresolved counterexamples. Avoid repeating unchanged checks. "
                "If the patch is ready, perform final verification then submit using the original submission command. "
                "Do not claim success merely from old passing tests.")
        prefix = ("Observed progress ledger (quoted tool state, not a success guarantee):\n"
                  + "Budget remaining: " + json.dumps(data["remaining"]) + "\n")
        if "next_action_hint" in data:
            prefix += data["next_action_hint"] + "\n"
        checks = list(self.unverified_checks.values())[-4:]
        if checks:
            prefix += "Unverified reproduction outputs retained for follow-up assertions (may contain counterexamples; not proof of pass/fail):\n"
            prefix += json.dumps([{"command": e["command"][-400:], "summary": e["summary"][-400:],
                                   "revision": e["revision"], "current_version": e["revision"] == self.revision}
                                  for e in checks]) + "\n"
        return prefix + json.dumps(data, sort_keys=True)

    def serialize(self) -> dict:
        return asdict(self)
