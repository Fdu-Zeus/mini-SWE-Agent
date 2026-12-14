"""Execute task actions only inside an operator-prepared, restricted QEMU guest."""

import json
import platform
import shlex
import subprocess
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict

from minisweagent.environments.docker import DockerEnvironment
from minisweagent.utils.serialize import recursive_merge

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / ".runtime/isolation/linux_vm/runs"
GUEST_EXEC = r'''
import json, os, signal, subprocess, sys, tempfile
request = json.load(sys.stdin)
assert os.getuid() == 20000, "Task commands require the unprivileged agent account"
environment = {"HOME":"/home/agent", "USER":"agent", "LANG":"C.UTF-8",
    "PATH":"/work/bin:/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE":"1",
    "PAGER":"cat", "GIT_PAGER":"cat", "GIT_TERMINAL_PROMPT":"0"}
with tempfile.TemporaryFile() as capture:
    shell = ["bash", "-e", "-o", "pipefail", "-c"] if request.get("strict_shell") else ["bash", "-c"]
    process = subprocess.Popen(shell + [request["command"]],cwd=request["cwd"],
        env=environment,stdin=subprocess.DEVNULL,stdout=capture,stderr=subprocess.STDOUT,start_new_session=True)
    timed_out = False
    try:
        process.wait(timeout=request["timeout"])
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid,signal.SIGKILL)
        process.wait()
    capture.seek(0)
    raw = capture.read(8388609)
truncated = len(raw) > 8388608
output = raw[:8388608].decode("utf-8",errors="replace")
if truncated: output += "\n[environment output truncated at 8 MiB]"
print(json.dumps({"output":output,"returncode":124 if timed_out else process.returncode,
    "exception_info":"Guest command timed out; process group killed" if timed_out else "",
    "extra":{"output_truncated":truncated,"timed_out":timed_out}}))
'''


class QemuEnvironmentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_dir: str
    cwd: str = "/work/testbed"
    timeout: int = 45
    strict_shell: bool = False


class QemuEnvironment:
    _check_finished = DockerEnvironment._check_finished

    def __init__(self, **kwargs):
        self.config = QemuEnvironmentConfig(**kwargs)
        run = Path(self.config.run_dir).resolve()
        if not run.is_relative_to(RUNS.resolve()):
            raise ValueError("Only operator-prepared project VM runs are accepted")
        self.state = json.loads((run / "state.json").read_text())
        state = self.state
        command = Path(f"/proc/{state['pid']}/cmdline").read_bytes().decode().split("\0")
        if state["overlay"] not in " ".join(command) or state["guest_user"] != "agent":
            raise ValueError("VM identity does not match its prepared state")
        if state.get("host_exports") or state.get("api_credentials_in_guest"):
            raise ValueError("Task guest must have no host exports or API credentials")
        if any(flag in command for flag in ["-virtfs", "-fsdev", "-virtiofs", "-vnc"]):
            raise ValueError("Unexpected host export or public console")
        network = command[command.index("-netdev") + 1]
        expected = f"user,id=tasknet,restrict=on,hostfwd=tcp:127.0.0.1:{state['ssh_port']}-:22"
        if network != expected or state["vcpus"] != 2 or state["memory_mib"] != 4096:
            raise ValueError("Unexpected guest resource/network configuration")
        cwd = PurePosixPath(self.config.cwd)
        if not cwd.is_relative_to("/work") or ".." in cwd.parts or not 0 < self.config.timeout <= 300:
            raise ValueError("Task work directory and timeout are restricted")
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "IdentitiesOnly=yes",
            "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UserKnownHostsFile=" + str(run / "known_hosts"), "-i", state["key_file"],
            "-p", str(state["ssh_port"]), "agent@127.0.0.1"]

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        duration = timeout or self.config.timeout
        if not isinstance(action.get("command"), str) or not 0 < duration <= 300:
            raise ValueError("Expected a bash command and bounded timeout")
        result = subprocess.run(self.ssh + ["python3 -c " + shlex.quote(GUEST_EXEC)],
            input=json.dumps({"command": action["command"], "cwd": cwd or self.config.cwd, "timeout": duration,
                              "strict_shell": self.config.strict_shell}),
            capture_output=True, text=True, timeout=duration + 20)
        if result.returncode:
            raise RuntimeError("VM control transport failed: " + result.stderr[-1000:])
        output = json.loads(result.stdout)
        self._check_finished(output)
        return output

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {"info": {"config": {"environment": self.config.model_dump(),
                "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}"},
                "vm": {k: self.state[k] for k in ["base_sha256", "vcpus", "memory_mib", "guest_user", "guest_network"]}}}
