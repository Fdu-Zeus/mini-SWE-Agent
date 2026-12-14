import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / 'scripts/evidence'))
from supervise_full_research import recovery_deadline, validate_supervisor_revision


def test_explicit_new_recovery_window_never_resets_original_resource_deadline():
    state = {'started_at': 100, 'wall_hours': 72, 'token_cap': 50000000}
    assert recovery_deadline(state, 100+10*3600) == 100+6*3600
    assert recovery_deadline(state, 100+10*3600, 1) == 100+11*3600
    assert recovery_deadline(state, 100+71.5*3600, 2) == 100+72*3600
    assert state == {'started_at': 100, 'wall_hours': 72, 'token_cap': 50000000}
    with pytest.raises(ValueError):
        recovery_deadline(state, 100, 7)
    assert recovery_deadline(state | {'service_recovery_deadline': 40000}, 39000) == 40000


def test_supervisor_only_git_revision_requires_identical_frozen_algorithm_and_config(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    algorithm = root / 'algorithm.py'
    supervisor = root / 'scripts/evidence/supervise_full_research.py'
    supervisor.parent.mkdir(parents=True)
    algorithm.write_text('frozen algorithm\n')
    supervisor.write_text('first supervisor\n')
    def commit(message):
        subprocess.run(['git', 'add', '.'], cwd=root, check=True)
        subprocess.run(['git', '-c', 'user.name=Regression Control', '-c', 'user.email=control@localhost',
                        'commit', '-qm', message], cwd=root, check=True)
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    old = commit('control base')
    output = tmp_path / 'campaign'
    dev = output / 'development'
    configs = dev / 'configs'
    configs.mkdir(parents=True)
    config = configs / 'method.yaml'
    config.write_text('budget: 200000\n')
    (dev / 'source_sha256.json').write_text(json.dumps({'algorithm.py': hashlib.sha256(algorithm.read_bytes()).hexdigest()}))
    (dev / 'config_sha256.json').write_text(json.dumps({'method.yaml': hashlib.sha256(config.read_bytes()).hexdigest()}))
    supervisor.write_text('bounded recovery supervisor\n')
    new = commit('supervisor recovery')
    assert validate_supervisor_revision(root, output, old, new)['changed_paths'] == ['scripts/evidence/supervise_full_research.py']
    config.write_text('budget: 999999\n')
    with pytest.raises(ValueError, match='Frozen source/config mismatch'):
        validate_supervisor_revision(root, output, old, new)
    config.write_text('budget: 200000\n')
    algorithm.write_text('changed algorithm\n')
    with pytest.raises(ValueError, match='Frozen source/config mismatch'):
        validate_supervisor_revision(root, output, old, new)
    changed = commit('unacceptable algorithm change')
    with pytest.raises(ValueError, match='algorithm or evaluator'):
        validate_supervisor_revision(root, output, old, changed)
