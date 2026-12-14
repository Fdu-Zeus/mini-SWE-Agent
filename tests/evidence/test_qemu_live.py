import os

import pytest

from minisweagent.environments.qemu import QemuEnvironment
from minisweagent.exceptions import Submitted


@pytest.fixture
def guest():
    run = os.getenv("EVIDENCE_VM_TEST_RUN")
    if not run:
        pytest.skip("Requires an operator-prepared live restricted Linux VM")
    return QemuEnvironment(run_dir=run,cwd="/work")


def test_nonroot_identity_and_no_host_credentials(guest):
    result = guest.execute({"command": "python3 -c \"import os,pathlib; assert os.getuid()==20000; assert not pathlib.Path('/host-mount').exists(); assert not any('KEY' in k or 'TOKEN' in k for k in os.environ); print('ISOLATED')\""})
    assert result["returncode"] == 0 and result["output"].strip() == "ISOLATED"


def test_timeout_kills_guest_command_and_keeps_transport_usable(guest):
    result = guest.execute({"command":"sleep 30 & echo $!; wait"},timeout=1)
    assert result["returncode"] == 124 and result["extra"]["timed_out"]
    pid = int(result["output"].strip())
    check = guest.execute({"command": f"python3 -c \"from pathlib import Path; p=Path('/proc/{pid}/stat'); assert not p.exists() or p.read_text().split()[2]=='Z'; print('CLEAN')\""})
    assert check["returncode"] == 0 and "CLEAN" in check["output"]


def test_upstream_submission_semantics_and_failed_commands(guest):
    assert guest.execute({"command":"exit 7"})["returncode"] == 7
    with pytest.raises(Submitted) as error:
        guest.execute({"command":"printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\npatch-body\\n'"})
    assert error.value.messages[0]["extra"]["submission"] == "patch-body\n"
