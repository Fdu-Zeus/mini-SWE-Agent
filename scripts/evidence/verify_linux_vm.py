"""Operator-run Linux guest isolation and controlled-fixture checks; no model calls."""

import hashlib
import json
import subprocess
import time
import uuid
from pathlib import Path

from linux_vm import BASE, ROOT, alive, load_state, ssh_arguments

GUEST_SCRIPT = r'''
import json, os, socket, subprocess, tempfile, time
from pathlib import Path
report = {"uid": os.getuid(), "kernel": os.uname().release}
assert report["uid"] == 20000
report["groups"] = os.getgroups()
assert report["kernel"] != "3.10.0-1160.el7.x86_64"
assert subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0
report["sudo_denied"] = True
report["cap_eff"] = next(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith("CapEff:"))
assert int(report["cap_eff"].split()[1], 16) == 0
for name in ["/etc/shadow"]:
    try:
        Path(name).read_bytes()
    except (PermissionError, FileNotFoundError, IsADirectoryError):
        pass
    else:
        raise AssertionError("Unexpected access: " + name)
mounts = Path("/proc/mounts").read_text()
assert not any(kind in mounts for kind in [" 9p ", " virtiofs ", " fuse.sshfs "])
report["host_filesystem_exports"] = False
report["network"] = []
for host, port in [("1.1.1.1", 443), ("10.0.2.2", 22)]:
    started = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=2):
            raise AssertionError("Unexpected guest outbound access")
    except OSError as error:
        report["network"].append({"host": host, "port": port, "blocked": True,
            "error": type(error).__name__, "seconds": time.monotonic()-started})
assert not any(Path.home().joinpath(".ssh").glob("id_*"))
report["private_ssh_keys_present"] = False
work = Path(tempfile.mkdtemp(prefix="environment_fixture_", dir="/work"))
source = work / "calc.py"
source.write_text("def add(a, b):\n    return a - b\n")
(work / "test_calc.py").write_text("from calc import add\ndef test_add():\n    assert add(2, 3) == 5\n    assert add(-2, 3) == 1\n")
for command in [["git","init","-q"], ["git","add","calc.py","test_calc.py"],
                ["git","-c","user.name=Environment Fixture","-c","user.email=fixture@invalid","commit","-qm","baseline"]]:
    subprocess.run(command,cwd=work,check=True,capture_output=True)
command = ["python3", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
started = time.monotonic()
before = subprocess.run(command, cwd=work, capture_output=True, text=True)
assert before.returncode == 1 and "1 failed" in before.stdout
source.write_text("def add(a, b):\n    return a + b\n")
after = subprocess.run(command, cwd=work, capture_output=True, text=True)
assert after.returncode == 0 and "1 passed" in after.stdout
patch = subprocess.check_output(["git","diff","--","calc.py"],cwd=work,text=True)
assert "-    return a - b" in patch and "+    return a + b" in patch
report["fixture"] = {"kind": "operator-written synthetic environment check; no model",
    "before_exit": before.returncode, "after_exit": after.returncode,
    "seconds": time.monotonic()-started, "git_diff": patch}
started = time.monotonic()
subprocess.run(["python3","-m","venv",str(work/"venv")],check=True,capture_output=True)
report["venv_pip"] = subprocess.check_output([str(work/"venv/bin/python"),"-m","pip","--version"],text=True).strip()
report["venv_creation_seconds"] = time.monotonic()-started
report["python"] = subprocess.check_output(["python3", "--version"], text=True).strip()
report["git"] = subprocess.check_output(["git", "--version"], text=True).strip()
report["passed"] = True
print(json.dumps(report))
'''


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run.resolve()
    state = load_state(run)
    assert alive(state), "VM is not running"
    assert state["host_exports"] == []
    forbidden = ["-virtfs", "-fsdev", "-virtiofs", "-device vfio", "-vnc"]
    assert not any(option in " ".join(state["command"]) for option in forbidden)
    started = time.monotonic()
    result = subprocess.run(ssh_arguments(run, state) + ["python3 -"], input=GUEST_SCRIPT,
                            capture_output=True, text=True, timeout=90)
    output = ROOT / "artifacts/isolation" / ("linux_" + run.name) / (time.strftime("check_%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=True)
    (output / "guest_stdout.txt").write_text(result.stdout)
    (output / "guest_stderr.txt").write_text(result.stderr)
    (output / "guest_script.py").write_text(GUEST_SCRIPT)
    assert result.returncode == 0, result.stderr[-3000:]
    guest = json.loads(result.stdout)
    latencies = []
    for _ in range(3):
        tick = time.monotonic()
        subprocess.run(ssh_arguments(run, state) + ["python3 -c 'assert 2+3 == 5'"],
                       check=True, capture_output=True, timeout=30)
        latencies.append(time.monotonic() - tick)
    status = Path(f"/proc/{state['pid']}/status").read_text()
    resource = {line.split(":",1)[0]: line.split(":",1)[1].strip()
                for line in status.splitlines() if line.startswith(("VmRSS:","VmSize:","Threads:"))}
    port_hex = f"{state['ssh_port']:04X}"
    listeners = [line.split()[1] for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
                 if line.split()[1].endswith(":" + port_hex) and line.split()[3] == "0A"]
    assert listeners == ["0100007F:" + port_hex], listeners
    disk_paths = [BASE / "ubuntu-22.04-minimal-cloudimg-amd64.img", run / "disk.qcow2", run / "seed.iso"]
    disk = {str(path.relative_to(BASE)): {"file_bytes": path.stat().st_size,
            "allocated_bytes": path.stat().st_blocks * 512} for path in disk_paths}
    report = {"guest": guest, "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "elapsed_seconds": time.monotonic()-started,
              "ssh_python_seconds": latencies, "host_qemu_resources": resource,
              "ssh_listen": listeners, "disks": disk, "run": str(run),
              "boot_to_test_seconds": time.time()-state["started_at"], "report_dir": str(output), "passed": True}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
