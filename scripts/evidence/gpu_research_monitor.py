"""Hourly GPU audit. Auxiliary load is disabled unless all operator attestations are present."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from linux_vm import ROOT
from research_cohort import write_json

REQUIRED = ("exclusive_gpu", "policy_allows_auxiliary", "no_extra_charge", "no_quota_violation")
stopping = False


def sample() -> dict:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=uuid,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
    processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15)
    return {"time": time.time(), "gpu": gpu.stdout.strip(), "processes": processes.stdout.strip(),
            "status": gpu.returncode or processes.returncode}


def eligible(authorization: dict, campaign: dict, observation: dict) -> tuple[bool, str]:
    if not all(authorization.get(k) is True for k in REQUIRED) or not authorization.get("policy_reference"):
        return False, "Exclusive access / platform policy / zero charge attestation unavailable"
    if not time.time() < authorization.get("valid_until", 0) <= time.time() + 86400:
        return False, "Authorization missing or expired"
    if campaign.get("gpu_state") != "Idle" or campaign.get("gpu_pending") or campaign.get("controller_pid"):
        return False, "Experiment controller has not released the GPU for auxiliary use"
    if any(j.get("status") == "Running" for j in campaign.get("jobs", {}).values()):
        return False, "Formal experiment running"
    if observation["status"] or observation["processes"]:
        return False, "GPU process or observation failure"
    lines = observation["gpu"].splitlines()
    if len(lines) != 1:
        return False, "Exactly one assigned GPU required"
    fields = [p.strip() for p in lines[0].split(",")]
    if len(fields) != 6 or float(fields[3]) > 1024 or float(fields[5]) >= 75:
        return False, "Memory or temperature threshold"
    return True, "Explicitly authorized idle GPU"


def stop_signal(*_):
    global stopping
    stopping = True


def worker(args):
    lock = (ROOT / "research/gpu_resource.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    authorization = json.loads(args.authorization.read_text())
    campaign = json.loads((args.campaign / "manifest.json").read_text())
    allowed, reason = eligible(authorization, campaign, sample())
    if not allowed:
        raise ValueError(reason)
    import torch

    os.nice(19)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(512 / (torch.cuda.get_device_properties(0).total_memory / 1024**2))
    left = torch.ones((2048, 2048), device="cuda", dtype=torch.float16)
    right = torch.ones_like(left)
    output = torch.empty_like(left)
    began, last_check = time.monotonic(), 0.0
    duty = 0.7
    while not stopping and time.monotonic() - began < args.worker_seconds:
        cycle = time.monotonic()
        while time.monotonic() - cycle < duty:
            torch.mm(left, right, out=output)
            torch.cuda.synchronize()
        if time.monotonic() - last_check >= 10:
            campaign = json.loads((args.campaign / "manifest.json").read_text())
            observation = sample()
            fields = [p.strip() for p in observation["gpu"].split(",")]
            if campaign.get("controller_pid") or campaign.get("gpu_state") != "Idle" or campaign.get("gpu_pending"):
                break
            if observation["status"] or len(fields) != 6 or float(fields[3]) > 1024 or float(fields[5]) >= 75:
                break
            # Own namespace PID may differ from NVML PID; any unexplained additional process stops work.
            if len(observation["processes"].splitlines()) != 1:
                break
            duty = min(0.8, max(0.05, duty + (70 - float(fields[1])) * 0.002))
            write_json(ROOT / "research/gpu_auxiliary_heartbeat.json", observation | {"pid": os.getpid(), "duty": duty})
            last_check = time.monotonic()
        time.sleep(max(0, 1 - (time.monotonic() - cycle)))
    torch.cuda.synchronize()
    write_json(ROOT / "research/gpu_auxiliary_finished.json", {"pid": os.getpid(), "seconds": time.monotonic() - began})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--enable-idle", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-seconds", type=int, default=300)
    args = parser.parse_args()
    if not 1 <= args.worker_seconds <= 1800 or not 0 < args.hours <= 72:
        parser.error("Bounded duration required")
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop_signal)
    if args.worker:
        if args.authorization is None:
            parser.error("Operator authorization required")
        worker(args)
        return
    lock = (ROOT / "research/gpu_monitor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.monotonic() + args.hours * 3600
    while not stopping and time.monotonic() < deadline:
        observation = sample()
        campaign = json.loads((args.campaign / "manifest.json").read_text()) if (args.campaign / "manifest.json").exists() else {}
        authorization = json.loads(args.authorization.read_text()) if args.authorization else {}
        allowed, reason = eligible(authorization, campaign, observation)
        entry = observation | {"auxiliary_eligible": allowed, "reason": reason, "stage": campaign.get("stage")}
        with (ROOT / "research/gpu_hourly.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        if allowed and args.enable_idle:
            subprocess.run([sys.executable, str(Path(__file__)), "--worker", "--campaign", str(args.campaign),
                            "--authorization", str(args.authorization), "--worker-seconds", str(args.worker_seconds)], check=True,
                           timeout=args.worker_seconds + 60)
        for _ in range(3600):
            if stopping or time.monotonic() >= deadline:
                break
            time.sleep(1)


if __name__ == "__main__":
    main()
