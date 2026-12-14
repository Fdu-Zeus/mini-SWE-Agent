"""Run a single pre-existing repository image. Never run model commands on the host."""

import json
import platform
import subprocess
import time
import uuid
from pathlib import Path

import typer
import yaml

from minisweagent import __version__
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.evidence.core import SelectionConfig, TokenCounter
from minisweagent.evidence.model import ContextModel, EnvironmentRepository
from minisweagent.models import get_model

app = typer.Typer(add_completion=False)


def assert_safe_environment(config: dict):
    allowed = {"PAGER", "MANPAGER", "LESS", "PIP_PROGRESS_BAR", "TQDM_DISABLE", "BASH_ENV"}
    if config.get("forward_env") or set(config.get("env", {})) - allowed:
        raise ValueError("Only whitelisted non-secret task environment variables are accepted")
    if "BASH_ENV" in config.get("env", {}) and config["env"]["BASH_ENV"] != "/home/agent/.bashrc":
        raise ValueError("Task activation script must belong to the prepared non-root task image")
    if config.get("executable", "docker") != "docker":
        raise ValueError("This runner requires Docker")
    if "interpreter" in config and config["interpreter"] != ["bash", "-c"]:
        raise ValueError("Task interpreter must be bash -c")
    if "run_args" in config:
        raise ValueError("Sandbox run_args are fixed by the runner; mounts and privileged flags are not accepted")


@app.command()
def main(config: Path, issue: Path, output: Path, task_id: str = "manual", tokenizer: str = "",
         mode: str = "", context_window: int = 0):
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    task = issue.read_text(encoding="utf-8")
    if "api_key" in cfg["model"].get("model_kwargs", {}):
        raise ValueError("Remove api_key from YAML; use api_key_env")
    cfg.setdefault("selection", {})
    if mode:
        cfg["selection"]["mode"] = mode
    if context_window:
        cfg["selection"]["context_window"] = context_window
    selection = SelectionConfig(**cfg["selection"])
    configured_output = cfg["model"].get("model_kwargs", {}).get("max_tokens")
    if configured_output != selection.output_reserve:
        raise ValueError("model max_tokens must equal selection.output_reserve")
    env_config = dict(cfg["environment"])
    assert_safe_environment(env_config)
    image = env_config["image"]
    image_info = json.loads(subprocess.run(["docker", "image", "inspect", image], check=True,
                                           capture_output=True, text=True).stdout)[0]
    if output.exists():
        raise ValueError("Output exists; choose a fresh run directory to preserve earlier results")
    output.mkdir(parents=True)
    manifest = {"run_id": uuid.uuid4().hex, "task_id": task_id, "mini_version": __version__,
                "upstream_commit": "a83fcae82d2a08f0ee0c688f9d137b3566c097f8", "config": cfg,
                "python": platform.python_version(), "image_id": image_info["Id"],
                "image_digests": image_info.get("RepoDigests", []), "started_at": time.time()}
    task_manifest = issue.parent / "task.json"
    if task_manifest.exists():
        allowed = {"instance_id", "repo", "base_commit", "version", "dataset", "dataset_revision", "split", "issue_sha256"}
        manifest["task"] = {k: v for k, v in json.loads(task_manifest.read_text()).items() if k in allowed}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = DockerEnvironment(**(env_config | {"interpreter": ["bash", "-c"], "run_args": [
        "--rm", "--pull=never", "--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=256", "--memory=8g", "--cpus=2", "--user=65534:65534",
    ]}))
    agent = None
    try:
        if expected_commit := manifest.get("task", {}).get("base_commit"):
            result = env.execute({"command": "git rev-parse HEAD"})
            if result["returncode"] != 0 or result["output"].strip() != expected_commit:
                raise ValueError("Task image checkout does not match the pinned base commit")
        model = ContextModel(get_model(config=cfg["model"]), selection=selection,
                             repository=EnvironmentRepository(env), counter=TokenCounter(tokenizer or None,
                             template_kwargs=cfg["model"].get("model_kwargs", {}).get("extra_body", {}).get("chat_template_kwargs")),
                             task=task)
        agent = DefaultAgent(model, env, **(cfg["agent"] | {"output_path": output / "trajectory.traj.json"}))
        result = agent.run(task)
        (output / "submission.patch").write_text(result.get("submission", ""), encoding="utf-8")
    finally:
        if agent is not None:
            agent.save(output / "trajectory.traj.json")
        manifest["finished_at"] = time.time()
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Cleanup is synchronous on Windows as well as Linux.
        subprocess.run(["docker", "rm", "-f", env.container_id], check=True, capture_output=True)
        env.container_id = None


if __name__ == "__main__":
    app()
