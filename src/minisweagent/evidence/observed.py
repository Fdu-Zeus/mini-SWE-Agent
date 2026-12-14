"""Version and feedback instrumentation around the unchanged upstream bash action protocol."""

import json
import shlex
import time

from minisweagent.environments.qemu import QemuEnvironment
from minisweagent.evidence.progress import ProgressLedger


VERSION_SCRIPT = r'''
import hashlib,json,pathlib,subprocess
r=pathlib.Path.cwd().resolve()
diff=subprocess.run(['git','diff','--binary','HEAD'],capture_output=True,check=True).stdout
head=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,check=True).stdout
names=subprocess.run(['git','ls-files','--others','--exclude-standard','-z'],capture_output=True,check=True).stdout.decode().split('\0')
h=hashlib.sha256(head+diff); modified={}
changed=subprocess.run(['git','diff','--name-only','HEAD'],capture_output=True,check=True).stdout.decode().splitlines()
for n in sorted(set(filter(None,names))):
 p=r/n
 if p.is_file() and not p.is_symlink() and r in p.resolve().parents and p.stat().st_size<=2097152:
  v=hashlib.sha256(p.read_bytes()).hexdigest();h.update(n.encode()+v.encode());modified[n]=v
for n in changed:
 p=r/n
 modified[n]=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() and not p.is_symlink() else 'deleted_or_unavailable'
print(json.dumps({'revision':h.hexdigest(),'modified':modified}))
'''


class ObservedQemuEnvironment(QemuEnvironment):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ledger = ProgressLedger()
        self.observer_calls = 0
        self.observer_seconds = 0.0
        self.version = self.inspect_version()
        self.ledger.revision = self.version["revision"]
        self.ledger.modified = self.version["modified"]

    def inspect_version(self) -> dict:
        started = time.monotonic()
        result = super().execute({"command": "python3 -c " + shlex.quote(VERSION_SCRIPT)})
        self.observer_calls += 1
        self.observer_seconds += time.monotonic() - started
        if result["returncode"]:
            raise RuntimeError("Cannot observe repository revision: " + result["output"][-1000:])
        return json.loads(result["output"])

    def execute_internal(self, action: dict) -> dict:
        return super().execute(action)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        before = self.version
        result = super().execute(action, cwd, timeout=timeout)
        after = self.inspect_version()
        self.ledger.observe(action["command"], result, before, after)
        self.version = after
        return result

    def serialize(self) -> dict:
        data = super().serialize()
        data["observed_progress"] = self.ledger.serialize()
        data["observer_overhead"] = {"calls": self.observer_calls, "seconds": self.observer_seconds}
        return data
