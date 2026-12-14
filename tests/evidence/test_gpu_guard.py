import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/evidence"))

from gpu_research_monitor import REQUIRED, eligible


def test_auxiliary_requires_every_authorization_and_never_competes_with_experiment():
    idle = {"gpu_state": "Idle", "gpu_pending": False, "jobs": {}}
    gpu = {"status": 0, "processes": "", "gpu": "GPU-uuid, 0, 0, 0, 80000, 35"}
    authorization = {k: True for k in REQUIRED} | {"valid_until": time.time() + 3600, "policy_reference": "operator attested"}
    assert eligible(authorization, idle, gpu)[0]
    for name in REQUIRED:
        assert not eligible(authorization | {name: False}, idle, gpu)[0]
    assert not eligible({}, idle, gpu)[0]
    assert not eligible(authorization, idle | {"controller_pid": 123}, gpu)[0]
    assert not eligible(authorization, idle | {"jobs": {"a": {"status": "Running"}}}, gpu)[0]
    assert not eligible(authorization, idle | {"gpu_pending": True}, gpu)[0]
    assert not eligible(authorization, idle, gpu | {"processes": "999, another-user, 12"})[0]
    assert not eligible(authorization, idle, gpu | {"gpu": "GPU-uuid, 0, 0, 0, 80000, 80"})[0]
