"""Positive infrastructure control with upstream scripted model; never an LLM repair score."""

import base64
import json
import os
import runpy
import shlex
import uuid
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.qemu import QemuEnvironment
from minisweagent.evidence.core import SelectionConfig
from minisweagent.evidence.model import ContextModel, EnvironmentRepository
from minisweagent.evidence.fit_first import FitFirstContextModel
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output


@pytest.mark.parametrize(("mode", "context_policy"), [
    ("original", "legacy"), ("truncate", "legacy"), ("evidence", "legacy"), ("evidence", "fit_first")])
def test_real_vm_agent_control_edits_tests_submits_and_applies_cleanly(mode,context_policy,monkeypatch):
    vm = os.getenv("EVIDENCE_VM_TEST_RUN")
    if not vm:
        pytest.skip("Requires a trusted live VM; no LLM or API calls")
    root = Path(__file__).parents[2]
    monkeypatch.syspath_prepend(str(root/"scripts/evidence"))
    fixture = runpy.run_path(str(root/"scripts/evidence/run_vm_smoke.py"))
    directory = "/work/control_"+uuid.uuid4().hex
    base = QemuEnvironment(run_dir=vm,cwd="/work")
    public = base64.b64encode(json.dumps(fixture["FILES"]).encode()).decode()
    setup = f'''import json,base64,pathlib,subprocess
root=pathlib.Path({directory!r});root.mkdir()
for name,text in json.loads(base64.b64decode({public!r})).items():(root/name).write_text(text)
bin=pathlib.Path('/work/bin');bin.mkdir(exist_ok=True)
if not (bin/'python').exists():(bin/'python').symlink_to('/usr/bin/python3')
for cmd in [['git','init','-q'],['git','add','.'],['git','-c','user.name=Scripted Control','-c','user.email=control@invalid','commit','-qm','baseline']]:subprocess.run(cmd,cwd=root,check=True,capture_output=True)
'''
    assert base.execute({"command":"python3 -c "+shlex.quote(setup)})["returncode"] == 0
    env = QemuEnvironment(run_dir=vm,cwd=directory)
    fixed = 'def slugify(title):\n    return "-".join(title.lower().split())\n'
    commands = ["cat slug.py; python3 -B -m pytest -q -p no:cacheprovider",
        "python3 -c "+shlex.quote("from pathlib import Path; Path('slug.py').write_text("+repr(fixed)+")"),
        "python3 -B -m pytest -q -p no:cacheprovider",
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git diff -- '*.py'"]
    outputs = []
    for index,command in enumerate(commands):
        identity = "control_"+str(index)
        value = make_toolcall_output(None,[{"id":identity,"type":"function","function":{
            "name":"bash","arguments":json.dumps({"command":command})}}],
            [{"command":command,"tool_call_id":identity}])
        value["extra"]["cost"] = 0
        outputs.append(value)
    context_class = ContextModel if context_policy == "legacy" else FitFirstContextModel
    model = context_class(DeterministicToolcallModel(outputs=outputs,cost_per_call=0),
        selection=SelectionConfig(mode=mode,context_window=16384,output_reserve=512,
                                  safety_margin=512,record_context=True),
        repository=EnvironmentRepository(env),task=fixture["ISSUE"])
    artifacts = root/"artifacts/tests"/("scripted_vm_"+uuid.uuid4().hex)
    agent = DefaultAgent(model,env,system_template="Scripted infrastructure control, not a model benchmark.",
        instance_template="{{task}}",step_limit=5,cost_limit=0,output_path=artifacts/"trajectory.traj.json")
    result = agent.run(fixture["ISSUE"])
    assert result["exit_status"] == "Submitted" and "return" in result["submission"]
    observations = [m for m in agent.messages if m.get("role")=="tool"]
    assert [m["extra"]["returncode"] for m in observations] == [1,0,0]
    assert [m["tool_call_id"] for m in observations] == ["control_0","control_1","control_2"]
    assert len(model.records)==4
    assert model.repository.calls == (4 if mode == "evidence" and context_policy == "legacy" else 0)
    if context_policy == "fit_first":
        assert all(r["selection_trigger"] == "history_fits" for r in model.records)
    payload = base64.b64encode(json.dumps({"files":fixture["FILES"],"private":fixture["PRIVATE_TEST"],
                                          "patch":result["submission"]}).encode()).decode()
    verify = f'''import base64,json,pathlib,subprocess
data=json.loads(base64.b64decode({payload!r}));root=pathlib.Path({(directory+'_evaluator')!r});root.mkdir()
for name,text in data['files'].items():(root/name).write_text(text)
subprocess.run(['git','init','-q'],cwd=root,check=True,capture_output=True)
patch=root/'submission.patch';patch.write_text(data['patch'])
subprocess.run(['git','apply','--check',str(patch)],cwd=root,check=True,capture_output=True)
subprocess.run(['git','apply',str(patch)],cwd=root,check=True,capture_output=True)
(root/'test_private_slug.py').write_text(data['private'])
tests=subprocess.run(['python3','-B','-m','pytest','-q','-p','no:cacheprovider'],cwd=root,capture_output=True,text=True)
assert tests.returncode==0,tests.stdout+tests.stderr
print(tests.stdout)
'''
    evaluation = base.execute({"command":"python3 -c "+shlex.quote(verify)})
    assert evaluation["returncode"] == 0 and "8 passed" in evaluation["output"]
    (artifacts/"control_result.json").write_text(json.dumps({"kind":"scripted positive infrastructure control; not LLM benchmark",
        "mode":mode,"context_policy":context_policy,"vm":vm,"patch_applicable":True,
        "tests_passed":8,"http_requests":0,"scripted_model_queries":4},indent=2))
