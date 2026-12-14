"""Offline integrity and result checks; no API, GPU or task execution."""

from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/frozen_20261114"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_public_fields(value):
    if isinstance(value, dict):
        assert not {"test_patch", "patch", "problem_statement", "raw_model_message", "api_key"}.intersection(value), "Private/raw data in publication"
        for item in value.values():
            verify_public_fields(item)
    elif isinstance(value, list):
        for item in value:
            verify_public_fields(item)


def main():
    for index in ["executed_source_sha256.json", "published_sha256.json"]:
        for name, expected in read(ROOT / "provenance" / index).items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, "SHA256 mismatch: " + name
    for split in ["development", "heldout"]:
        for name, entry in read(ROOT / "provenance" / (split + "_config_publication.json")).items():
            path = ROOT / "configs/evidence/frozen_20261114" / split / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["published_sha256"], "Config provenance mismatch: " + name
    rows = read(RESULTS / "runs.json")["rows"]
    analysis = read(RESULTS / "analysis.json")
    invalid = read(RESULTS / "invalid_runs.json")
    assert len(rows) == len({(r["cohort"], r["job"]) for r in rows}) == analysis["valid_groups"] == 235
    assert analysis["terminal_groups"] == analysis["frozen_planned_groups"] == len(rows) + len(invalid) == 238
    assert len(invalid) == 3 and all(len(r["attempts"]) == 2 for r in invalid)
    assert Counter(r["status"] for r in rows) == {"Completed": 67, "Failed": 168}
    assert all(r["resolved"] == (r["status"] == "Completed") for r in rows)
    assert sum(r["http_requests"] for r in rows) == 4347
    assert sum(r["total_tokens"] for r in rows) == 22259508
    assert sum(r["all_attempt_known_tokens"] for r in rows) + sum(a["total_tokens"] for r in invalid for a in r["attempts"]) == analysis["campaign_known_actual_tokens_all_attempts"] == 22362283
    assert sum(r["all_attempt_unknown_reserved"] for r in rows) + sum(a["uncertain_reserved_tokens"] for r in invalid for a in r["attempts"]) == analysis["campaign_unknown_reserved_tokens_not_actual_usage"] == 54862
    for r in rows:
        assert r["input_tokens"] + r["output_tokens"] == r["total_tokens"]
        assert r["all_token_counts_match"] and not r["api_errors"]
    for group, methods in analysis["tables"].items():
        for method, entry in methods.items():
            selected = [r for r in rows if r["cohort"] + "/" + r["setting"] == group and r["method"] == method]
            assert len(selected) == entry["n"]
            for key in ["resolved", "total_tokens", "input_tokens", "output_tokens", "http_requests", "window_abort", "cumulative_abort"]:
                assert sum(r[key] for r in selected) == entry[key], (group, method, key)
    for group, pairs in analysis["paired_contrasts"].items():
        for pair in pairs.values():
            if not pair["n"]:
                continue
            left, right = ({r["task"]: r for r in rows if r["cohort"] + "/" + r["setting"] == group and r["method"] == pair[key]} for key in ["left_method", "right_method"])
            common = sorted(left.keys() & right.keys())
            assert len(common) == pair["n"]
            assert [t for t in common if right[t]["resolved"] and not left[t]["resolved"]] == pair["right_only_successes"]
            assert [t for t in common if left[t]["resolved"] and not right[t]["resolved"]] == pair["left_only_successes"]
    for file in [*RESULTS.glob("*.json"), *(ROOT / "configs/evidence/cohorts").glob("*.json")]:
        verify_public_fields(read(file))
    assert (ROOT / "LICENSE.md").is_file()
    print("Verified: 18 executed source files; 238 terminal groups, 235 valid, 3 Invalid; 4347 response records; tables and paired tasks match. No model calls.")


if __name__ == "__main__":
    main()
