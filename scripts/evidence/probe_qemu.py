"""Boot a 512-byte diagnostic program under QEMU TCG; not a Linux task sandbox."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path(".runtime/isolation/qemu/prefix"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    if args.output.exists():
        raise ValueError("Output exists; preserve prior diagnostics")
    args.output.mkdir(parents=True)
    marker = b"ISOLATION_TCG_BOOT_OK\n"
    # Real-mode x86 writes a marker to the debug console and exits via the diagnostic port.
    code = bytearray(b"\xfa\xba\xe9\x00")
    for byte in marker:
        code.extend([0xB0, byte, 0xEE])
    code.extend(b"\xba\xf4\x00\xb0\x10\xee\xf4\xeb\xfe")
    boot = args.output.resolve() / "boot-check.bin"
    boot.write_bytes(bytes(code).ljust(510, b"\x00") + b"\x55\xaa")
    env = {name: os.environ[name] for name in ["PATH", "LANG", "LC_ALL"] if name in os.environ}
    env["LD_LIBRARY_PATH"] = ":".join(str(prefix / p) for p in [
        "lib/x86_64-linux-gnu", "usr/lib/x86_64-linux-gnu", "usr/lib/qemu"])
    env["QEMU_MODULE_DIR"] = str(prefix / "usr/lib/x86_64-linux-gnu/qemu")
    command = [str(prefix / "usr/bin/qemu-system-x86_64"), "-machine", "pc,accel=tcg", "-smp", "1",
               "-L", str(prefix / "usr/share/qemu"),
               "-m", "64M", "-display", "none", "-vga", "none", "-serial", "none", "-monitor", "none",
               "-debugcon", "stdio", "-global", "isa-debugcon.iobase=0xe9", "-nic", "none", "-no-reboot",
               "-bios", str(prefix / "usr/share/seabios/bios-256k.bin"),
               "-drive", f"file={boot},format=raw,if=floppy,readonly=on", "-boot", "a",
               "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"]
    started = time.monotonic()
    result = subprocess.run(command, env=env, capture_output=True, timeout=30)
    report = {"kind": "qemu_tcg_boot_diagnostic", "uid": os.getuid(), "memory_mib": 64, "vcpus": 1,
              "kvm_used": False, "guest_network": False, "host_directory_exports": False,
              "seconds": time.monotonic() - started, "exit_code": result.returncode,
              "stdout": result.stdout.decode(errors="replace"), "stderr": result.stderr.decode(errors="replace"),
              "passed": result.returncode == 33 and marker in result.stdout,
              "limitations": "Only diagnostic guest code booted; Linux, SSH, Python and task isolation not yet validated"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
