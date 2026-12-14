import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2] / 'scripts/evidence'))
from run_research_campaign import disk_guard_reason, project_allocated_bytes


def test_allocated_disk_counts_sparse_blocks_and_hardlinks_once(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    sparse = root / 'vm.qcow2'
    with sparse.open('wb') as stream:
        stream.seek(8 * 1024**2)
        stream.write(b'X')
    os.link(sparse, root / 'same_blocks.qcow2')
    expected = (root.stat().st_blocks + sparse.stat().st_blocks) * 512
    assert project_allocated_bytes(root) == expected < sparse.stat().st_size


def test_project_disk_guard_does_not_follow_symlinks_into_other_projects(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    external = tmp_path / 'other_project_data'
    external.write_bytes(b'X' * 65536)
    link = root / 'external'
    link.symlink_to(external)
    expected = (root.stat().st_blocks + link.lstat().st_blocks) * 512
    assert project_allocated_bytes(root) == expected


def test_shared_disk_activity_is_not_charged_as_project_growth():
    gib = 1024**3
    assert disk_guard_reason(4*gib, 40688*gib, 80) is None
    assert disk_guard_reason(4*gib, 40522*gib, 80) is None
    assert disk_guard_reason(4*gib, 49*gib, 80) == 'shared_disk_low_free_space'
    assert disk_guard_reason(80*gib, 40522*gib, 80) == 'project_total_allocation_cap'
