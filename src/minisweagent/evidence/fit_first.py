"""Isolated fit-first ablation: retain complete legal history before considering evidence."""

from dataclasses import replace

from minisweagent.evidence.core import ContextSelector
from minisweagent.evidence.glm_tokens import CalibratedContextModel
from minisweagent.evidence.model import ContextModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


class FitFirstContextModel(ContextModel):
    def _select_context(self, messages: list[dict], issue: str) -> tuple[dict, list[dict], dict]:
        limit = self.selection.context_window - self.selection.output_reserve - self.selection.safety_margin
        if self.selection.mode != "evidence" or self.counter.request(messages, [BASH_TOOL]) > limit:
            files, selected, record = super()._select_context(messages, issue)
            record.update(context_policy="fit_first", selection_trigger="overflow" if self.selection.mode == "evidence"
                          else "baseline_mode")
            return files, selected, record
        selected, record = ContextSelector(replace(self.selection, mode="original"), self.counter).select(
            messages, [], [BASH_TOOL], issue=issue)
        record.update(mode="evidence", context_policy="fit_first", selection_trigger="history_fits",
                      candidate_count=0, evidence_tokens=0, selected_runtime_evidence=0,
                      selected_repository_evidence=0, rejected={}, request_limit=limit, history_limit=limit,
                      original_input_estimate=record["input_estimate"])
        return {}, selected, record

    def serialize(self) -> dict:
        data = super().serialize()
        data["context_selection"]["policy"] = "fit_first"
        return data


class CalibratedFitFirstContextModel(FitFirstContextModel, CalibratedContextModel):
    pass
