import json
import shlex
import time
from dataclasses import asdict

from minisweagent.evidence.core import ContextBudgetError, ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


SNAPSHOT_SCRIPT = '''import json, pathlib, subprocess
root = pathlib.Path.cwd().resolve()
paths = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"], check=True, capture_output=True).stdout.decode().split("\\0")
terms = set(ISSUE_TERMS)
paths = sorted(set(filter(None, paths)), key=lambda p: (-sum(t in p.lower() for t in terms), p))
files = {}
total = 0
for name in paths[:300]:
    p = root / name
    if p.is_symlink() or not p.is_file() or root not in p.resolve().parents or any(x.startswith(".") for x in p.relative_to(root).parts):
        continue
    size = p.stat().st_size
    if size > 65536 or total + size > 1048576:
        continue
    files[name] = p.read_text(encoding="utf-8", errors="replace")
    total += size
print(json.dumps(files))
'''


class EnvironmentRepository:
    """Read tracked Python source through the same sandbox as agent actions."""

    def __init__(self, environment):
        self.environment = environment
        self.calls = 0
        self.seconds = 0.0

    def snapshot(self, issue: str) -> dict[str, str]:
        from minisweagent.evidence.core import words

        script = SNAPSHOT_SCRIPT.replace("ISSUE_TERMS", repr(sorted(words(issue))))
        started = time.monotonic()
        result = self.environment.execute({"command": "python -c " + shlex.quote(script)})
        self.calls += 1
        self.seconds += time.monotonic() - started
        if result["returncode"] != 0:
            raise RuntimeError("Repository snapshot failed: " + result.get("output", "")[-1000:])
        return json.loads(result["output"])


class ContextModel:
    """Model decorator: the upstream agent retains the complete original messages."""

    def __init__(self, model, *, selection: SelectionConfig, repository=None, counter=None, task: str | None = None):
        self.model = model
        self.selection = selection
        self.counter = counter or TokenCounter()
        self.selector = ContextSelector(selection, self.counter)
        self.extractor = EvidenceExtractor()
        self.repository = repository
        self.task = task
        self.records: list[dict] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reserved_tokens = 0
        self.charged_tokens = 0
        self.agent_queries = 0

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _select_context(self, messages: list[dict], issue: str) -> tuple[dict, list[dict], dict]:
        files = self.repository.snapshot(issue) if self.repository and self.selection.mode == "evidence" else {}
        candidates = self.extractor.extract(issue, messages, files) if self.selection.mode == "evidence" else []
        selected, record = self.selector.select(messages, candidates, [BASH_TOOL], issue=issue)
        return files, selected, record

    def query(self, messages: list[dict], **kwargs) -> dict:
        self.agent_queries += 1
        for attempt in range(self.selection.request_attempts):
            before = len(self.records)
            try:
                return self._query_once(messages, **kwargs)
            except Exception as error:
                status = getattr(error, "status_code", None)
                transient = status in {500, 502, 503, 504} or type(error).__name__ in {
                    "APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout"}
                if not transient or status in {401, 403, 429} or attempt + 1 >= self.selection.request_attempts or len(self.records) == before:
                    raise
                self.records[-1].update(retry_same_agent_step=True, retry_after_seconds=self.selection.retry_backoff_seconds,
                                        request_attempt_in_agent_query=attempt + 1)
                time.sleep(self.selection.retry_backoff_seconds)
        raise RuntimeError("Bounded request loop ended without response")

    def _query_once(self, messages: list[dict], **kwargs) -> dict:
        started = time.monotonic()
        cpu_started = time.process_time()
        if self.selection.max_requests and len(self.records) >= self.selection.max_requests:
            raise ContextBudgetError("Physical HTTP request cap reached before another attempt")
        if len(messages) < 2:
            raise ValueError("Missing system/task messages")
        issue = str(messages[1].get("content", "")) if self.task is None else self.task
        files, selected, record = self._select_context(messages, issue)
        reservation = record["input_estimate"] + self.selection.output_reserve
        balance = self.charged_tokens if self.selection.budget_accounting == "actual_v2" else self.reserved_tokens
        if balance + reservation > self.selection.max_total_tokens:
            raise ContextBudgetError("Cumulative request/output reservation limit reached before API call")
        self.reserved_tokens += reservation
        self.charged_tokens += reservation
        record.update({"step": len(self.records), "selection_seconds": time.monotonic() - started,
                       "selection_host_cpu_seconds": time.process_time() - cpu_started,
                       "agent_query_index": self.agent_queries,
                       "reserved_tokens_total": self.reserved_tokens, "history_message_count": len(messages),
                       "request_reservation": reservation, "budget_protocol": self.selection.budget_accounting})
        if self.selection.record_repository_snapshots and self.selection.mode == "evidence":
            record["repository_snapshot"] = files
        if self.repository:
            record["repository_scan_calls_total"] = getattr(self.repository, "calls", 0)
            record["repository_scan_seconds_total"] = getattr(self.repository, "seconds", 0.0)
        if self.selection.record_context:
            record["messages"] = selected
        self.records.append(record)
        request_started = time.monotonic()
        try:
            response = self.model.query(selected, **kwargs)
        except FormatError as error:
            record["format_error"] = True
            record["format_error_messages"] = error.messages
            self._usage(error.messages[0], record)
            raise
        except Exception as error:
            record["request_error_type"] = type(error).__name__
            record["request_error_status"] = getattr(error, "status_code", None)
            record["usage_missing"] = True
            raise
        finally:
            record["model_seconds"] = time.monotonic() - request_started
        self._usage(response, record)
        return response

    def _usage(self, response: dict, record: dict):
        record["raw_model_message"] = response
        usage = response.get("extra", {}).get("response", {}).get("usage") or {}
        record["usage"] = usage
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        if self.selection.budget_accounting == "actual_v2":
            if not all(isinstance(usage.get(k), int) and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")):
                record["usage_missing"] = True
                raise ContextBudgetError("Valid usage required for actual_v2 settlement; reservation retained")
            actual = usage["prompt_tokens"] + usage["completion_tokens"]
            self.charged_tokens += actual - record["request_reservation"]
            record.update(charged_tokens_total=self.charged_tokens,
                          refunded_tokens=record["request_reservation"] - actual)
            if actual > record["request_reservation"] or self.charged_tokens > self.selection.max_total_tokens:
                raise ContextBudgetError("Provider usage exceeded admitted reservation")
        if usage.get("prompt_tokens", 0) > record["input_estimate"]:
            record["counter_underestimated"] = True
            raise ContextBudgetError("Server prompt usage exceeded local estimate; tokenizer calibration required")

    def serialize(self) -> dict:
        data = self.model.serialize()
        data["context_selection"] = {"config": asdict(self.selection), "records": self.records,
                                     "task_text": self.task,
                                     "counter": self.counter.method, "prompt_tokens": self.prompt_tokens,
                                     "completion_tokens": self.completion_tokens,
                                     "reserved_tokens": self.reserved_tokens}
        data["context_selection"]["charged_tokens"] = self.charged_tokens
        data["context_selection"]["agent_queries"] = self.agent_queries
        return data
