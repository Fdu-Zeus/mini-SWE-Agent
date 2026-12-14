"""Offline input-selection analysis on fixed recorded actions; never a repair evaluation."""

import copy
import hashlib
import json
import time
from dataclasses import replace

from minisweagent.evidence.core import ContextBudgetError, ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def replay_trajectory(data: dict, windows: list[int], *, config: SelectionConfig | None = None,
                      counter: TokenCounter | None = None, write_contexts: bool = False) -> dict:
    messages = data.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Replay input must contain complete system/task messages")
    boundaries = sorted({2, *(i for i, m in enumerate(messages) if i >= 2 and m.get("role") == "assistant")})
    if not windows or any(not isinstance(w, int) or w <= 0 for w in windows):
        raise ValueError("At least one positive context window is required")
    snapshots = {}
    entries = list(data.get("repository_snapshots", []))
    context_data = data.get("context_selection", {})
    for record in context_data.get("records", []):
        if "repository_snapshot" in record:
            entries.append({"message_count": record["history_message_count"], "files": record["repository_snapshot"]})
    for entry in entries:
        boundary = entry["message_count"]
        files = entry["files"]
        if boundary not in boundaries or boundary in snapshots:
            raise ValueError("Each snapshot must belong to one unique recorded query boundary")
        if not isinstance(files, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in files.items()):
            raise ValueError("Repository snapshots must map paths to text")
        snapshots[boundary] = files
    task = context_data.get("task_text")
    if task is None:
        task = data.get("task_text")
    if task is not None and not isinstance(task, str):
        raise ValueError("task_text must be a string")
    counter = counter or TokenCounter()
    config = config or SelectionConfig()
    rows = []
    summaries = []
    for window in sorted(set(windows)):
        for mode in ["original", "truncate", "evidence"]:
            cfg = replace(config, mode=mode, context_window=window)
            selector = ContextSelector(cfg, counter)
            extractor = EvidenceExtractor()
            stopped = False
            reserved = 0
            selected_count = 0
            estimates = []
            for boundary in boundaries:
                row = {"context_window": window, "mode": mode, "source_message_count": boundary,
                       "repository_snapshot_available": boundary in snapshots}
                if stopped:
                    row["status"] = "not_replayed_after_budget_stop"
                    rows.append(row)
                    continue
                prefix = copy.deepcopy(messages[:boundary])
                issue = task if task is not None else str(prefix[1].get("content", ""))
                started = time.perf_counter()
                candidates = extractor.extract(issue, prefix, snapshots.get(boundary, {})) if mode == "evidence" else []
                try:
                    selected, record = selector.select(prefix, candidates, [BASH_TOOL], issue=issue)
                    reservation = record["input_estimate"] + cfg.output_reserve
                    if reserved + reservation > cfg.max_total_tokens:
                        raise ContextBudgetError("Cumulative request/output reservation limit reached")
                except ContextBudgetError as error:
                    row.update(status="would_stop_at_budget", reason=str(error),
                               analysis_seconds=time.perf_counter() - started)
                    stopped = True
                    rows.append(row)
                    continue
                reserved += reservation
                estimates.append(record["input_estimate"])
                selected_count += len(record["selected"])
                row.update(status="fits", input_estimate=record["input_estimate"],
                           full_history_estimate=counter.request(prefix, [BASH_TOOL]),
                           selected_count=len(record["selected"]), candidate_count=len(candidates),
                           rejected=record.get("rejected", {}), selected=record["selected"],
                           analysis_seconds=time.perf_counter() - started)
                if write_contexts:
                    row["messages"] = selected
                rows.append(row)
            summaries.append({"context_window": window, "mode": mode,
                              "recorded_queries": len(boundaries), "queries_fitting_before_stop": len(estimates),
                              "all_recorded_queries_fit": not stopped,
                              "cumulative_input_estimate": sum(estimates), "reserved_tokens": reserved,
                              "selected_evidence": selected_count})
    return {"kind": "offline_fixed_trace_analysis", "input_kind": data.get("input_kind", "recorded_trajectory"),
            "source_sha256": hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
            "counter": counter.method, "repository_policy": "exact query-boundary snapshots only; never final checkout",
            "limitations": ["No model was queried or command executed", "Recorded future actions are held fixed",
                            "Alternative decisions, real token usage and repair success are not measured"],
            "summaries": summaries, "rows": rows}
