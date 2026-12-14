"""Operator-only QEMU Linux guest lifecycle. No host directory exports or guest API credentials."""

import argparse
import hashlib
import json
import os
import socket
import shutil
import subprocess
import tempfile
import time
import uuid
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".runtime/isolation/linux_vm"
PREFIX = ROOT / ".runtime/isolation/qemu/prefix"
IMAGE = BASE / "ubuntu-22.04-minimal-cloudimg-amd64.img"


def environment():
    env = {k: os.environ[k] for k in ["PATH", "LANG", "LC_ALL"] if k in os.environ}
    env["LD_LIBRARY_PATH"] = ":".join(str(PREFIX / p) for p in [
        "lib/x86_64-linux-gnu", "usr/lib/x86_64-linux-gnu", "usr/lib/qemu"])
    env["QEMU_MODULE_DIR"] = str(PREFIX / "usr/lib/x86_64-linux-gnu/qemu")
    return env


def image_command(*args):
    return subprocess.run([str(PREFIX / "usr/bin/qemu-img"), *args], env=environment(), check=True,
                          capture_output=True, text=True, timeout=60).stdout


def load_state(run: Path):
    run = run.resolve()
    if not run.is_relative_to((BASE / "runs").resolve()):
        raise ValueError("Run directory must be below the project VM runs directory")
    return json.loads((run / "state.json").read_text())


def save_state(run: Path, state: dict):
    (run / "state.json").write_text(json.dumps(state, indent=2))


def prepare():
    import pycdlib
    import yaml

    os.umask(0o077)
    result = subprocess.run(["gpgv", "--keyring", "/usr/share/keyrings/ubuntu-cloudimage-keyring.gpg",
                             str(BASE / "SHA256SUMS.gpg"), str(BASE / "SHA256SUMS")], capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Ubuntu checksum signature verification failed")
    checks = {line.split()[1].lstrip("*"): line.split()[0] for line in (BASE / "SHA256SUMS").read_text().splitlines()}
    expected = checks[IMAGE.name]
    actual = hashlib.sha256(IMAGE.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Base image SHA256 mismatch")
    info = json.loads(image_command("info", "--output=json", str(IMAGE)))
    if info["format"] != "qcow2" or info.get("backing-filename"):
        raise ValueError("Expected a self-contained QCow2 base image")
    if info["virtual-size"] > 8 * 1024**3:
        raise ValueError("Image exceeds approved virtual disk limit")
    secrets = ROOT.parent / ".secrets"
    secrets.mkdir(mode=0o700, exist_ok=True)
    secrets.chmod(0o700)
    key = secrets / "vm_agent_ed25519"
    if not key.exists():
        if key.with_suffix(".pub").exists():
            raise ValueError("Incomplete pre-existing guest keypair")
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "evidence-vm-only", "-f", str(key)], check=True)
    if key.stat().st_mode & 0o077:
        raise PermissionError("Guest key must be owner-readable only")
    public = key.with_suffix(".pub").read_text().strip()
    run = BASE / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    overlay = run / "disk.qcow2"
    image_command("create", "-f", "qcow2", "-F", "qcow2", "-b", str(IMAGE), str(overlay), "8G")
    packages = sorted((BASE / "apt-cache/archives").glob("*.deb"))
    if not packages or sum(p.stat().st_size for p in packages) > 256 * 1024**2:
        raise ValueError("Expected approved small offline guest tool packages")
    user_data = {
        "hostname": "evidence-worker", "manage_etc_hosts": True, "timezone": "UTC",
        "users": [{"name": "agent", "uid": 20000, "groups": ["users"], "sudo": None, "lock_passwd": True,
                   "shell": "/bin/bash", "ssh_authorized_keys": [public]}],
        "ssh_pwauth": False, "disable_root": True, "ssh_deletekeys": True,
        "package_update": False, "package_upgrade": False,
        "bootcmd": [["systemctl", "mask", "apt-daily.service", "apt-daily-upgrade.service",
                     "snapd.service", "snapd.socket", "snapd.seeded.service"]],
        "write_files": [{"path": "/etc/ssh/sshd_config.d/90-evidence.conf", "owner": "root:root", "permissions": "0644",
                         "content": "PasswordAuthentication no\nPermitRootLogin no\nAllowUsers agent\nAllowTcpForwarding no\nAllowAgentForwarding no\nX11Forwarding no\nPermitTunnel no\n"}],
        "runcmd": [["mkdir", "-p", "/work", "/mnt/evidence-seed"], ["chown", "agent:agent", "/work"],
                   ["mount", "-o", "ro", "/dev/sr0", "/mnt/evidence-seed"],
                   ["sh", "-c", "dpkg -i /mnt/evidence-seed/packages/*.deb >/var/log/evidence-packages.log 2>&1"],
                   ["umount", "/mnt/evidence-seed"], ["systemctl", "restart", "ssh"],
                   ["sh", "-c", "git --version && python3 -m pytest --version && python3 -c 'import venv' && echo EVIDENCE_CLOUD_INIT_DONE >/var/tmp/evidence-ready"]],
    }
    network = {"version": 2, "ethernets": {"tasknet": {"match": {"macaddress": "52:54:00:12:34:56"},
        "set-name": "eth0", "dhcp4": False, "dhcp6": False, "link-local": [],
        "addresses": ["10.0.2.15/24"], "routes": [{"to": "default", "via": "10.0.2.2"}]}}}
    files = {"user-data": "#cloud-config\n" + yaml.safe_dump(user_data, sort_keys=False),
             "meta-data": yaml.safe_dump({"instance-id": run.name, "local-hostname": "evidence-worker"}),
             "network-config": yaml.safe_dump(network)}
    iso = pycdlib.PyCdlib()
    iso.new(interchange_level=3, joliet=3, rock_ridge="1.09", vol_ident="CIDATA")
    buffers = []
    for index, (name, content) in enumerate(files.items()):
        raw = content.encode()
        buffer = BytesIO(raw)
        buffers.append(buffer)
        iso.add_fp(buffer, len(raw), iso_path=f"/SEED{index}.;1", rr_name=name, joliet_path="/" + name)
        (run / name).write_text(content)
    iso.add_directory(iso_path="/PACKAGES", rr_name="packages", joliet_path="/packages")
    package_manifest = {}
    for index, package in enumerate(packages):
        iso.add_file(str(package), iso_path=f"/PACKAGES/P{index:05d}.DEB;1",
                     rr_name=package.name, joliet_path="/packages/" + package.name)
        package_manifest[package.name] = {"sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                                          "bytes": package.stat().st_size}
    (run / "packages.json").write_text(json.dumps(package_manifest, indent=2))
    iso.write(str(run / "seed.iso"))
    iso.close()
    state = {"run_dir": str(run), "base_image": str(IMAGE), "base_sha256": actual,
             "overlay": str(overlay), "seed": str(run / "seed.iso"), "key_file": str(key),
             "vcpus": 2, "memory_mib": 4096, "virtual_disk_gib": 8, "host_exports": [],
             "guest_user": "agent", "guest_network": "restricted user network; loopback SSH forward only",
             "api_credentials_in_guest": False, "status": "prepared"}
    save_state(run, state)
    print(json.dumps(state, indent=2))


def alive(state):
    pid = state.get("pid")
    path = Path(f"/proc/{pid}/cmdline") if pid else None
    return bool(path and path.exists() and state["overlay"].encode() in path.read_bytes())


def clone(run: Path):
    source = load_state(run)
    if alive(source) or source.get("task_executed"):
        raise ValueError("Clone only a stopped, trusted preparation guest")
    target = BASE / "runs" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8])
    target.mkdir(parents=True, mode=0o700)
    state = {k: source[k] for k in ["base_sha256", "key_file", "vcpus", "memory_mib", "virtual_disk_gib",
             "host_exports", "guest_user", "guest_network", "api_credentials_in_guest"]}
    image_command("create", "-f", "qcow2", "-F", "qcow2", "-b", source["overlay"], str(target/"disk.qcow2"))
    shutil.copy2(source["seed"], target/"seed.iso")
    state.update(run_dir=str(target), base_image=source["overlay"], overlay=str(target/"disk.qcow2"),
                 seed=str(target/"seed.iso"), status="prepared", prepared_parent=str(run),
                 prepared_parent_sha256=hashlib.sha256(Path(source["overlay"]).read_bytes()).hexdigest())
    save_state(target,state)
    print(json.dumps(state,indent=2))
    return target


def start(run: Path):
    state = load_state(run)
    if alive(state):
        raise ValueError("VM already running")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    control = Path(tempfile.mkdtemp(prefix="evidence-vm-"))
    command = [str(PREFIX / "usr/bin/qemu-system-x86_64"), "-machine", "pc,accel=tcg", "-smp", "2", "-m", "4096M",
               "-L", str(PREFIX / "usr/share/qemu"), "-bios", str(PREFIX / "usr/share/seabios/bios-256k.bin"),
               "-display", "none", "-vga", "none", "-monitor", "none", "-serial", "stdio", "-no-reboot",
               "-drive", f"file={state['overlay']},if=virtio,format=qcow2",
               "-drive", f"file={state['seed']},media=cdrom,readonly=on",
               "-netdev", f"user,id=tasknet,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:22",
               "-device", "virtio-net-pci,netdev=tasknet,mac=52:54:00:12:34:56,romfile=",
               "-object", "rng-random,id=rng0,filename=/dev/urandom", "-device", "virtio-rng-pci,rng=rng0",
               "-qmp", f"unix:{control / 'qmp.sock'},server=on,wait=off"]
    with (run / "console.log").open("ab") as log:
        process = subprocess.Popen(command, env=environment(), stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    state.update(pid=process.pid, ssh_port=port, qmp=str(control / "qmp.sock"), command=command,
                 started_at=time.time(), status="starting")
    save_state(run, state)
    time.sleep(1)
    if not alive(state):
        raise RuntimeError((run / "console.log").read_text(errors="replace")[-3000:])
    print(json.dumps({"run": str(run), "pid": process.pid, "ssh_port": port, "status": "starting"}))


def ssh_arguments(run: Path, state: dict):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "IdentitiesOnly=yes",
            "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=" + str(run / "known_hosts"), "-i", state["key_file"],
            "-p", str(state["ssh_port"]), "agent@127.0.0.1"]


def status(run: Path):
    state = load_state(run)
    running = alive(state)
    result = subprocess.run(ssh_arguments(run, state) + ["test -f /var/tmp/evidence-ready && python3 --version"],
                            capture_output=True, text=True, timeout=15) if running else None
    print(json.dumps({"alive": running, "ssh_ready": bool(result and result.returncode == 0),
                      "output": result.stdout if result else "", "ssh_error": result.stderr[-300:] if result else "",
                      "console_tail": (run / "console.log").read_text(errors="replace")[-1800:] if not result or result.returncode else ""}, indent=2))


def qmp(state, command):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect(state["qmp"])
        with sock.makefile("rwb") as stream:
            json.loads(stream.readline())
            for request in ["qmp_capabilities", command]:
                stream.write((json.dumps({"execute": request}) + "\n").encode())
                stream.flush()
                while True:
                    response = json.loads(stream.readline())
                    if "return" in response:
                        break
                    if "error" in response:
                        raise RuntimeError(str(response["error"]))


def stop(run: Path):
    state = load_state(run)
    forced = False
    if alive(state):
        qmp(state, "system_powerdown")
        for _ in range(45):
            if not alive(state):
                break
            time.sleep(1)
        if alive(state):
            qmp(state, "quit")
            forced = True
    state.update(status="stopped", stopped_at=time.time(), forced_stop=forced)
    save_state(run, state)
    print(json.dumps({"stopped": not alive(state), "forced": forced, "run": str(run)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "clone", "start", "status", "stop"])
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.run is None:
        parser.error("--run is required")
    else:
        {"clone": clone, "start": start, "status": status, "stop": stop}[args.action](args.run.resolve())
