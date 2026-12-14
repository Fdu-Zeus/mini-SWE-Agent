"""Rebuild the first frozen development task and validate it without actor inference."""

import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/evidence'))

import run_dev_pilot as legacy
from linux_vm import load_state
from research_cohort import cohort_paths, materialize, prepare_task, write_json


def main():
    cohort = json.loads((ROOT / 'configs/evidence/cohorts/dev_cohort_v1.json').read_text())
    materialize(cohort)
    public, private, _ = cohort_paths('dev')
    legacy.PRIVATE = private
    task_id = cohort['ordered_tasks'][0]['instance_id']
    task = json.loads((public / task_id / 'task.json').read_text())
    base = Path(json.loads((ROOT / 'artifacts/setup/trusted_base.json').read_text())['run_dir'])
    output = ROOT / 'artifacts/research_v2' / ('recovery_environment_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    output.mkdir(parents=True)
    write_json(ROOT / 'research/recovery_control_active.json', {'output':str(output),'phase':'PREPARATION','model_calls':0})
    parent = prepare_task(task, base, output / 'preparation')
    baseline = legacy.evaluate(parent, task, output / 'baseline', '')
    row = json.loads((private / (task_id + '.json')).read_text())
    gold = legacy.evaluate(parent, task, output / 'gold', row['patch'])
    result = {'kind':'new-instance environment controls; not an actor repair score', 'base':str(parent),
        'infrastructure_base':str(base),'baseline':baseline,'gold':gold,
        'parent_sha256':hashlib.sha256(Path(load_state(parent)['overlay']).read_bytes()).hexdigest()}
    write_json(output / 'result.json', result)
    if baseline['resolved'] or any(baseline['missing'].values()) or baseline['failure']['PASS_TO_PASS'] or not gold['resolved']:
        write_json(ROOT / 'research/recovery_control_active.json', {'output':str(output),'phase':'INVALID_ENVIRONMENT','model_calls':0})
        raise ValueError('New-instance environment control failed; preserved raw tests, no model inference')
    write_json(ROOT / 'research/recovery_control_active.json', {'output':str(output),'phase':'VALIDATED','result':str(output/'result.json'),'model_calls':0})
    print(json.dumps({'output':str(output),'result':str(output/'result.json'),'baseline_fails':True,'gold_passes':True,'model_calls':0}))


if __name__ == '__main__':
    main()
