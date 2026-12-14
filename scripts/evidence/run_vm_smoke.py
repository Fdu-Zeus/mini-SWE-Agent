"""Small real-model workflow check on an artificial repository, never a SWE-bench score."""

import argparse
import base64
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from linux_vm import BASE, ROOT, alive, clone, load_state, ssh_arguments, start, stop
from minisweagent.environments.qemu import QemuEnvironment

FILES = {
    "slug.py": 'def slugify(title):\n    """Return lowercase words joined by single dashes."""\n    return title.lower().replace(" ", "-")\n',
    "test_slug.py": 'from slug import slugify\ndef test_basic():\n    assert slugify("Red Fox") == "red-fox"\ndef test_whitespace():\n    assert slugify("  Red   Fox  ") == "red-fox"\n',
    "README.md": "Small artificial Python repository used only for infrastructure smoke tests.\n",
}
ISSUE = "slugify(title) should return lowercase words separated by one dash. Leading and trailing whitespace must be ignored, and consecutive whitespace (including tabs/newlines) must collapse to a single separator. Empty or whitespace-only input should return an empty string. Fix slug.py and keep the existing tests unchanged."
PRIVATE_TEST = '''import pytest
from slug import slugify
@pytest.mark.parametrize(("value","expected"), [("", ""),("  ", ""),("A\\tB", "a-b"),("A\\nB", "a-b"),("Hello\\t  WORLD\\n", "hello-world"),("CAFÉ  Déjà", "café-déjà")])
def test_private(value,expected):
    assert slugify(value)==expected
'''


def ready(run: Path) -> None:
    state = load_state(run)
    for _ in range(45):
        if not alive(state):
            raise RuntimeError("VM exited during boot")
        try:
            result = subprocess.run(ssh_arguments(run,state)+["test -f /var/tmp/evidence-ready && id -u"],
                                    capture_output=True,text=True,timeout=12)
        except subprocess.TimeoutExpired:
            time.sleep(3)
            continue
        if result.returncode == 0 and result.stdout.strip() == "20000":
            (run/"workflow_ready.json").write_text(json.dumps({"boot_observed_seconds":time.time()-state["started_at"]}))
            return
        time.sleep(3)
    raise TimeoutError("Task VM did not become ready")


def fresh(source: Path, registry: Path) -> Path:
    run = clone(source)
    registry.write_text(json.dumps({"run_dir":str(run),"stage":"booting"},indent=2))
    start(run)
    ready(run)
    return run


def fixture(run: Path) -> QemuEnvironment:
    env = QemuEnvironment(run_dir=str(run),cwd="/work")
    payload = base64.b64encode(json.dumps(FILES).encode()).decode()
    script = f'''import base64,json,os,pathlib,subprocess
files=json.loads(base64.b64decode({payload!r}))
root=pathlib.Path('/work/testbed');root.mkdir()
bin=pathlib.Path('/work/bin');bin.mkdir(exist_ok=True)
(bin/'python').symlink_to('/usr/bin/python3')
for name,content in files.items():(root/name).write_text(content)
env=os.environ|{{"GIT_AUTHOR_DATE":"2026-11-08T00:00:00Z","GIT_COMMITTER_DATE":"2026-11-08T00:00:00Z"}}
for cmd in [["git","init","-q"],["git","add","."],["git","-c","user.name=Smoke Fixture","-c","user.email=smoke@invalid","commit","-qm","public artificial task baseline"]]:subprocess.run(cmd,cwd=root,env=env,check=True,capture_output=True)
print(subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True))
'''
    result = env.execute({"command":"python3 -c "+shlex.quote(script)})
    if result["returncode"]:
        raise RuntimeError(result["output"])
    return QemuEnvironment(run_dir=str(run),cwd="/work/testbed")


def evaluate(env: QemuEnvironment, directory: Path) -> dict:
    patch = (directory/"submission.patch").read_text() if (directory/"submission.patch").exists() else ""
    payload = base64.b64encode(json.dumps({"patch":patch,"private":PRIVATE_TEST}).encode()).decode()
    script = f'''import base64,json,pathlib,subprocess
data=json.loads(base64.b64decode({payload!r}));p=pathlib.Path('/work/submission.patch');p.write_text(data['patch'])
baseline=subprocess.run(['python3','-B','-m','pytest','-q','-p','no:cacheprovider'],capture_output=True,text=True)
assert baseline.returncode==1, 'Expected the unpatched public fixture to fail'
check=subprocess.run(['git','apply','--check',str(p)],capture_output=True,text=True)
result={{'baseline_test_exit':baseline.returncode,'patch_applicable':bool(data['patch'].strip()) and check.returncode==0,'apply_error':check.stderr,'resolved':False,'kind':'synthetic workflow fixture; not SWE-bench'}}
if result['patch_applicable']:
 subprocess.run(['git','apply',str(p)],check=True)
 changed=subprocess.check_output(['git','diff','--name-only'],text=True).splitlines()
 result['changed_files']=changed
 if changed==['slug.py']:
  pathlib.Path('test_private_slug.py').write_text(data['private'])
  tests=subprocess.run(['python3','-B','-m','pytest','-q','-p','no:cacheprovider'],capture_output=True,text=True)
  result.update(resolved=tests.returncode==0,test_exit=tests.returncode,test_stdout=tests.stdout,test_stderr=tests.stderr)
 subprocess.run(['git','reset','--hard','HEAD'],check=True,capture_output=True)
 pathlib.Path('test_private_slug.py').unlink(missing_ok=True)
print(json.dumps(result))
'''
    result = env.execute({"command":"python3 -c "+shlex.quote(script)})
    if result["returncode"]:
        raise RuntimeError(result["output"])
    evaluation = json.loads(result["output"])
    (directory/"evaluation.json").write_text(json.dumps(evaluation,indent=2))
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/evidence/smoke_vm.yaml")
    parser.add_argument("--modes",nargs="+",default=["original","truncate","evidence"],choices=["original","truncate","evidence"])
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a fresh smoke output directory")
    args.output.mkdir(parents=True)
    (args.output/"issue.txt").write_text(ISSUE)
    runs = {}
    for mode in args.modes:
        print("START_MODE "+mode,flush=True)
        run = fresh(args.base_run,args.output/"active_vm.json")
        runs[mode] = str(run)
        (args.output/"vm_runs.json").write_text(json.dumps(runs,indent=2))
        try:
            fixture(run)
            command = [sys.executable,"-m","minisweagent.run.evidence_vm", "--config",str(args.config),
                "--issue",str(args.output/"issue.txt"),"--output",str(args.output/mode),"--vm-run",str(run),"--mode",mode]
            with (args.output/(mode+".log")).open("w") as log:
                result = subprocess.run(command,cwd=ROOT,env=os.environ|{"LOCAL_MODEL_API_KEY":"local-smoke-only",
                    "MSWEA_SILENT_STARTUP":"1","MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT":"1",
                    "LITELLM_LOCAL_MODEL_COST_MAP":"True","MSWEA_GLOBAL_CONFIG_DIR":str(ROOT/".runtime/mini-config")},
                    stdout=log,stderr=subprocess.STDOUT,timeout=720)
            print(json.dumps({"mode":mode,"runner_exit":result.returncode}),flush=True)
        finally:
            stop(run)
    evaluators = {}
    for mode in args.modes:
        print("START_INDEPENDENT_EVALUATOR "+mode,flush=True)
        evaluator = fresh(args.base_run,args.output/"active_vm.json")
        evaluator_state = load_state(evaluator)
        evaluator_state["task_executed"] = True
        (evaluator/"state.json").write_text(json.dumps(evaluator_state,indent=2))
        evaluators[mode] = str(evaluator)
        (args.output/"evaluator_vm.json").write_text(json.dumps({"runs":evaluators,"independent_of_actor":True},indent=2))
        try:
            env = fixture(evaluator)
            value = evaluate(env,args.output/mode)
            print(json.dumps({"mode":mode,"evaluation":value}),flush=True)
        finally:
            stop(evaluator)
    subprocess.run([sys.executable,str(ROOT/"scripts/evidence/summarize.py"),str(args.output),
                    "--output",str(args.output/"summary.csv")],check=True)
    print("WORKFLOW_SMOKE_COMPLETE",flush=True)


if __name__ == "__main__":
    main()
