"""Run the upstream agent loop in a VM with calibrated official GLM token counts."""

import hashlib
import json
import platform
import time
import uuid
from pathlib import Path

import typer
import yaml

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.qemu import QemuEnvironment
from minisweagent.evidence.core import SelectionConfig
from minisweagent.evidence.glm_tokens import CalibratedContextModel, GlmTokenCounter
from minisweagent.evidence.fit_first import CalibratedFitFirstContextModel
from minisweagent.evidence.model import EnvironmentRepository
from minisweagent.evidence.observed import ObservedQemuEnvironment
from minisweagent.evidence.coverage import CoverageRepository
from minisweagent.evidence.research import ResearchConfig, ResearchContextModel
from minisweagent.models import get_model

app = typer.Typer(add_completion=False)


@app.command()
def main(config: Path = typer.Option(...), issue: Path = typer.Option(...), output: Path = typer.Option(...),
         vm_run: Path = typer.Option(...), task_id: str = "workflow-smoke",
         mode: str = ""):
    cfg = yaml.safe_load(config.read_text())
    policies = {"legacy": CalibratedContextModel, "fit_first": CalibratedFitFirstContextModel,
                "research_v1": ResearchContextModel}
    policy = cfg.get("context_policy", "legacy")
    if policy not in policies:
        raise ValueError("Unknown context policy: " + policy)
    assets = Path(cfg["counter"]["path"]) / "asset_manifest.json"
    if hashlib.sha256(assets.read_bytes()).hexdigest() != cfg["counter"]["asset_manifest_sha256"]:
        raise ValueError("Tokenizer manifest differs from frozen experiment config")
    if "api_key" in cfg["model"].get("model_kwargs", {}):
        raise ValueError("Keep API credentials outside config and trajectories")
    if mode:
        cfg["selection"]["mode"] = mode
    selection = SelectionConfig(**cfg["selection"])
    if cfg["model"]["model_kwargs"]["max_tokens"] != selection.output_reserve:
        raise ValueError("Output reserve must match the request limit")
    if output.exists():
        raise ValueError("Use a new output directory; existing results are preserved")
    env = QemuEnvironment(run_dir=str(vm_run), **cfg["environment"])
    identity = env.execute({"command": "id -u; git rev-parse HEAD; git status --porcelain"})
    if identity["returncode"] or not identity["output"].startswith("20000\n"):
        raise ValueError("Task repository or non-root guest account unavailable")
    lines = identity["output"].splitlines()
    if len(lines) != 2:
        raise ValueError("Each task must start from a clean committed repository")
    raw_env = env
    if cfg.get("observe_progress") or policy == "research_v1":
        env = ObservedQemuEnvironment(run_dir=str(vm_run), **cfg["environment"])
    task_metadata = {}
    if (issue.parent/"task.json").exists():
        allowed = {"instance_id","repo","base_commit","version","dataset","dataset_revision","split","issue_sha256"}
        task_metadata = {k:v for k,v in json.loads((issue.parent/"task.json").read_text()).items() if k in allowed}
        if task_metadata.get("base_commit",lines[1]) != lines[1]:
            raise ValueError("Task checkout does not match its pinned base commit")
        if task_metadata.get("issue_sha256",hashlib.sha256(issue.read_bytes()).hexdigest()) != hashlib.sha256(issue.read_bytes()).hexdigest():
            raise ValueError("Task issue hash mismatch")
    state_path = vm_run / "state.json"
    state = json.loads(state_path.read_text())
    if state.get("task_executed"):
        raise ValueError("One agent run per fresh VM; do not reuse mutable task state")
    state["task_executed"] = True
    state_path.write_text(json.dumps(state, indent=2))
    output.mkdir(parents=True)
    task = issue.read_text()
    manifest = {"run_id": uuid.uuid4().hex, "task_id": task_id, "mini_version": __version__,
        "upstream_commit": "a83fcae82d2a08f0ee0c688f9d137b3566c097f8", "config": cfg,
        "environment_backend": "qemu-tcg", "vm_run": str(vm_run), "base_commit": lines[1],
        "prepared_parent_sha256": state.get("prepared_parent_sha256"), "python": platform.python_version(),
        "issue_sha256": hashlib.sha256(task.encode()).hexdigest(), "task": task_metadata, "started_at": time.time()}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
    agent = None
    try:
        research_kwargs = {}
        repository = EnvironmentRepository(raw_env)
        if policy == "research_v1":
            research = ResearchConfig(**cfg["research"])
            if research.max_calls != cfg["agent"]["step_limit"] or research.max_seconds != cfg["agent"]["wall_time_limit_seconds"]:
                raise ValueError("Research feedback limits must match actual agent limits")
            research_kwargs = {"research": research, "environment": env}
            repository = CoverageRepository(env) if research.coverage else repository
        model = policies[policy](get_model(config=cfg["model"]), selection=selection, task=task,
            repository=repository, counter=GlmTokenCounter(cfg["counter"]["path"]), **research_kwargs)
        agent = DefaultAgent(model, env, **(cfg["agent"] | {"output_path": output/"trajectory.traj.json"}))
        result = agent.run(task)
        (output/"submission.patch").write_text(result.get("submission", ""))
    finally:
        if agent is not None:
            agent.save(output/"trajectory.traj.json")
        manifest["finished_at"] = time.time()
        (output/"manifest.json").write_text(json.dumps(manifest,indent=2))
        actual = raw_env.execute({"command":"git diff --binary"})
        if actual["returncode"] == 0:
            (output/"working_tree.patch").write_text(actual["output"])


if __name__ == "__main__":
    app()
