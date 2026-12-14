import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT=Path(__file__).parents[2]
sys.path.insert(0,str(ROOT/'scripts/evidence'))
from run_research_campaign import configure
from minisweagent.evidence.core import SelectionConfig, TokenCounter
from minisweagent.evidence.model import EnvironmentRepository
from minisweagent.evidence.progress import ProgressLedger
from minisweagent.evidence.research import ResearchConfig, ResearchContextModel


class TrustedRepositoryControl:
    def __init__(self,path):
        self.path=path
        self.ledger=ProgressLedger(revision='controlled-source')
        self.observer_calls=0
        self.observer_seconds=0

    def execute(self,action):
        environment=os.environ | {'PATH':str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')}
        result=subprocess.run(['bash','-c',action['command']],cwd=self.path,text=True,capture_output=True,check=False,env=environment)
        return {'returncode':result.returncode,'output':result.stdout+result.stderr}


def repository(path):
    path.mkdir()
    (path/'module.py').write_text('# Traceback (most recent call last):\n# TypeError: documented condition\ndef target():\n    return 1\n')
    for cmd in [['git','init','-q'],['git','add','.'],['git','-c','user.name=Control','-c','user.email=control@localhost','commit','-qm','base']]:
        subprocess.run(cmd,cwd=path,check=True,capture_output=True)
    return TrustedRepositoryControl(path)


def messages(output):
    return [{'role':'system','content':'control'}, {'role':'user','content':'Fix target in module.py'},
        {'role':'assistant','content':'','tool_calls':[{'id':'control','type':'function','function':{'name':'bash','arguments':json.dumps({'command':'cat module.py'})}}]},
        {'role':'tool','tool_call_id':'control','content':output}]


@pytest.mark.parametrize(('output_size',),[(32,),(20000,)])
def test_fit_first_plus_ledger_has_one_config_delta_and_never_retrieves(tmp_path,output_size):
    base=yaml.safe_load((ROOT/'configs/evidence/cfff_glm_vm_tokens.yaml').read_text())
    baseline=configure(base,'fit_first_only')
    augmented=configure(base,'fit_first_plus_ledger')
    comparison=json.loads(json.dumps(augmented))
    comparison['research']['ledger']=False
    assert comparison==baseline
    env=repository(tmp_path/'repo')
    repo=EnvironmentRepository(env)
    model=ResearchContextModel(None,selection=SelectionConfig(**augmented['selection']),counter=TokenCounter(),
        repository=repo,environment=env,research=ResearchConfig(**augmented['research']))
    _,selected,record=model._select_context(messages('X'*output_size),'Fix target in module.py')
    assert repo.calls==0 and not record['selected'] and record['candidate_count']==0
    assert 'Observed progress ledger' in json.dumps(selected)
    assert record['selection_trigger']==('overflow' if output_size>10000 else 'history_fits')


def test_legacy_coverage_ablation_does_not_add_legacy_runtime_or_history(tmp_path):
    env=repository(tmp_path/'repo')
    result=env.execute({'command':'cat module.py'})
    state={'revision':'controlled-source','modified':{}}
    env.ledger.observe('cat module.py',result,state,state)
    msgs=messages(result['output'])
    msgs[-1]['extra']=result['extra'] | {'raw_output':result['output'],'returncode':result['returncode']}
    model=ResearchContextModel(None,selection=SelectionConfig(record_context=True),counter=TokenCounter(),
        repository=EnvironmentRepository(env),environment=env,
        research=ResearchConfig(history_policy='latest_only',coverage=False,state=True))
    _,_,record=model._select_context(msgs,'Fix target in module.py')
    assert record['selected'] and {e['source_type'] for e in record['selected']}=={'repository'}


def test_main_and_unaffected_configs_match_prior_frozen_protocol():
    frozen=os.getenv('PRIMARY_FROZEN_CONFIG_DIR')
    if not frozen:
        pytest.skip('Requires the actual primary campaign frozen configs')
    base=yaml.safe_load((ROOT/'configs/evidence/cfff_glm_vm_tokens.yaml').read_text())
    for method in ['original','truncate','evidence_v0','evidence_v1','fit_first_only','without_state','without_recovery']:
        assert configure(base,method)==yaml.safe_load((Path(frozen)/(method+'.yaml')).read_text())
