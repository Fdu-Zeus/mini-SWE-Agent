"""Individually configurable research mechanisms; upstream loop and action schema are unchanged."""

import json
import re
import time
from dataclasses import asdict, dataclass, replace

from minisweagent.evidence.core import ContextBudgetError, ContextSelector, Evidence, digest, validate_pairs
from minisweagent.evidence.glm_tokens import CalibratedContextModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


@dataclass
class ResearchConfig:
    history_policy: str = "fit_first_with_evidence"
    recent_k: int = 3
    ledger: bool = True
    coverage: bool = True
    state: bool = True
    recovery: bool = True
    max_calls: int = 30
    max_seconds: int = 1800
    ledger_tokens: int = 1600

    def __post_init__(self):
        if self.history_policy not in {"latest_only", "recent_k", "fit_first", "fit_first_with_evidence"}:
            raise ValueError("Unknown history preservation policy")
        if min(self.recent_k, self.max_calls, self.max_seconds, self.ledger_tokens) <= 0:
            raise ValueError("Research limits must be positive")


def exchanges(messages: list[dict]) -> list[list[dict]]:
    validate_pairs(messages)
    groups = []
    for m in messages[2:]:
        if m.get("role") == "tool" and groups:
            groups[-1].append(m)
        else:
            groups.append([m])
    return groups


def state_candidates(messages: list[dict], revision: str) -> list[Evidence]:
    result, seen = [], set()
    for i, message in reversed(list(enumerate(messages))):
        event = message.get("extra", {}).get("progress_observation")
        if not event or event["status"] in {"observation_only", "read_no_match"}:
            continue
        # Repeated trace prefixes/results of the same operation are one unit; changed inputs remain separate.
        key = (event["normalized"], event["revision"])
        if key in seen:
            continue
        seen.add(key)
        stale = event["revision"] != revision or event["changed_during_command"]
        content = f"Operation: {event['command']}\nObserved {event['status']}; revision={event['revision']}\n{event['summary']}"
        result.append(Evidence(digest(content)[:16], "runtime", f"messages:{i}", content, i, stale=stale))
    return result


class ResearchContextModel(CalibratedContextModel):
    def __init__(self, *args, research: ResearchConfig, environment, **kwargs):
        super().__init__(*args, **kwargs)
        self.research = research
        self.environment = environment
        self.started = time.monotonic()

    def _select_context(self, messages: list[dict], issue: str) -> tuple[dict, list[dict], dict]:
        cfg, rc, tools = self.selection, self.research, [BASH_TOOL]
        limit = cfg.context_window - cfg.output_reserve - cfg.safety_margin
        full_count = self.counter.request(messages, tools)
        clean = [{k: v for k, v in m.items() if k != "extra"} for m in messages]
        # Validate pinned roles/types before changing the prompt.
        validator = ContextSelector(replace(cfg, mode="truncate", evidence_budget=0), self.counter)
        validator.select(clean, [], tools, issue=issue)
        ledger = ""
        if rc.ledger:
            balance = self.charged_tokens if cfg.budget_accounting == "actual_v2" else self.reserved_tokens
            ledger = self.environment.ledger.render(token_remaining=max(0, cfg.max_total_tokens - balance),
                calls_remaining=rc.max_calls - len(self.records), seconds_remaining=rc.max_seconds - (time.monotonic() - self.started),
                recovery=rc.recovery)
            ledger = self.counter.clip(ledger, rc.ledger_tokens)
        # A separate user message before the paired suffix is data; never add an orphan tool message.
        def with_ledger(history):
            return history[:2] + ([{"role": "user", "content": ledger}] if ledger else []) + history[2:]
        fits = self.counter.request(with_ledger(clean), tools) <= limit
        fit_policy = rc.history_policy in {"fit_first", "fit_first_with_evidence"}
        data, candidates = {}, []
        if fit_policy and fits:
            selected = with_ledger(clean)
            record = {"selected": [], "rejected": {}, "candidate_count": 0, "evidence_tokens": 0}
            trigger = "history_fits"
        else:
            groups = exchanges(clean)
            if rc.history_policy == "latest_only":
                history = clean[:2] + [m for g in groups[-1:] for m in g]
            elif rc.history_policy == "recent_k":
                history = clean[:2] + [m for g in groups[-rc.recent_k:] for m in g]
            else:
                history = clean
            use_evidence = rc.history_policy != "fit_first"
            if use_evidence:
                files = self.repository.snapshot(issue) if not rc.coverage and self.repository else {}
                legacy = (self.extractor.extract(issue, messages, files)
                          if not rc.state or (not rc.coverage and self.repository) else [])
                if rc.coverage and self.repository:
                    data = self.repository.collect(issue, messages)
                    candidates.extend(self.repository.candidates())
                elif not rc.coverage:
                    candidates.extend(e for e in legacy if e.source_type == "repository")
                if rc.state:
                    candidates.extend(state_candidates(messages, self.environment.ledger.revision))
                else:
                    # Legacy history extraction remains available as an ablation, never sees private evaluator data.
                    candidates.extend(e for e in legacy if e.source_type in {"runtime", "history"})
            # Count progress data as pinned input, not as a retrievable candidate that can disappear.
            augmented = list(history)
            if ledger:
                augmented[1] = dict(history[1], content=(history[1].get("content") or "") + "\n\n" + ledger)
            mode = "evidence" if use_evidence else "truncate"
            selected, record = ContextSelector(replace(cfg, mode=mode), self.counter).select(augmented, candidates, tools, issue=issue)
            trigger = "overflow" if not fits else "configured_compression"
        validate_pairs(selected)
        estimate = self.counter.request(selected, tools)
        if estimate > limit:
            raise ContextBudgetError("Research context exceeded serialized input limit")
        record.update(mode=cfg.mode, context_policy="research_v1", research_config=asdict(rc),
            selection_trigger=trigger, input_estimate=estimate, original_input_estimate=full_count,
            request_limit=limit, ledger_tokens=self.counter.text(ledger),
            coverage_metadata=data.get("metadata", {}), observer_seconds=self.environment.observer_seconds,
            observer_calls=self.environment.observer_calls)
        return {}, selected, record

    def serialize(self) -> dict:
        data = super().serialize()
        data["context_selection"]["research"] = asdict(self.research)
        return data
