import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/evidence"))
from configure_run import configure


def test_runtime_configuration_preserves_protocol_and_checks_assets(tmp_path):
    asset = tmp_path / "vocabulary.json"
    asset.write_text("fixture bytes")
    manifest = tmp_path / "asset_manifest.json"
    manifest.write_text(json.dumps({"sha256": {asset.name: hashlib.sha256(asset.read_bytes()).hexdigest()}}))
    template = {"counter": {"path": "old", "asset_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()},
                "selection": {"context_window": 16384, "max_requests": 30}, "research": {"ledger": True},
                "model": {"api_key_env": "CFFF_API_KEY", "model_kwargs": {"api_base": "placeholder", "max_tokens": 2048}}}
    output = configure(template, tmp_path, "http://example.test/token/v1", "gateway.example.test")
    assert output["selection"] == template["selection"] and output["research"] == template["research"]
    assert output["model"]["model_kwargs"]["max_tokens"] == 2048
    assert template["model"]["model_kwargs"]["api_base"] == "placeholder"
    assert output["model"]["model_kwargs"]["extra_headers"] == {"Host": "gateway.example.test"}
    assert "api_key_file" not in output["model"] and "api_key" not in output["model"]["model_kwargs"]
    asset.write_text("changed")
    with pytest.raises(ValueError, match="asset hash mismatch"):
        configure(template, tmp_path, "http://example.test/token/v1")


@pytest.mark.parametrize(("url",), [("http://user:secret@example.test/v1",), ("http://example.test/v1?api_key=secret",), ("http://MODEL_GATEWAY/token/v1",)])
def test_credential_in_url_is_rejected_before_reading_assets(tmp_path, url):
    with pytest.raises(ValueError):
        configure({}, tmp_path, url)


def test_all_published_profiles_match_executed_configuration_rules():
    import yaml
    from run_research_campaign import configure as configure_method

    root = Path(__file__).parents[2]
    base = yaml.safe_load((root / "configs/evidence/cfff_glm_vm_tokens.yaml").read_text())
    for profile in (root / "configs/evidence/frozen_20261114/development").glob("*.yaml"):
        method = profile.stem.removesuffix("_pressure")
        assert configure_method(base, method, profile.stem.endswith("_pressure")) == yaml.safe_load(profile.read_text()), profile.name
