import json

import httpx
import pytest
from openai import APIConnectionError

from minisweagent.evidence.provider import EnvironmentKeyModel
from minisweagent.models.litellm_model import LitellmModel


def test_protected_key_file_is_resolved_only_during_request(tmp_path, monkeypatch):
    path = tmp_path / "credential"
    path.write_text("DUMMY_KEY_FOR_TEST")
    path.chmod(0o600)
    monkeypatch.delenv("CFFF_API_KEY", raising=False)
    monkeypatch.setattr(LitellmModel, "_query", lambda self, messages, **kwargs: kwargs["api_key"])
    model = EnvironmentKeyModel(model_name="openai/glm-5.3-flash", api_key_file=str(path))
    assert "DUMMY_KEY_FOR_TEST" not in json.dumps(model.serialize())
    assert model._query([]) == "DUMMY_KEY_FOR_TEST"


def test_key_file_permissions_and_config_literals_are_rejected(tmp_path, monkeypatch):
    path = tmp_path / "credential"
    path.write_text("DUMMY_KEY_FOR_TEST")
    path.chmod(0o644)
    monkeypatch.delenv("CFFF_API_KEY", raising=False)
    model = EnvironmentKeyModel(model_name="openai/glm-5.3-flash", api_key_file=str(path))
    with pytest.raises(PermissionError):
        model._query([])
    with pytest.raises(ValueError):
        EnvironmentKeyModel(model_name="openai/glm-5.3-flash", model_kwargs={"api_key": "DUMMY_KEY_FOR_TEST"})


def test_upstream_error_message_redacts_key(monkeypatch):
    monkeypatch.setenv("CFFF_API_KEY", "DUMMY_KEY_FOR_TEST")

    def fail(self, messages, **kwargs):
        raise APIConnectionError(message="failed " + kwargs["api_key"], request=httpx.Request("POST", "http://example.invalid"))

    monkeypatch.setattr(LitellmModel, "_query", fail)
    model = EnvironmentKeyModel(model_name="openai/glm-5.3-flash")
    with pytest.raises(APIConnectionError) as error:
        model._query([])
    assert "DUMMY_KEY_FOR_TEST" not in str(error.value) and "[REDACTED]" in str(error.value)


@pytest.mark.parametrize(("error_type",),[(ImportError,),(TypeError,)])
def test_program_errors_stop_before_any_retry(monkeypatch,error_type):
    monkeypatch.setenv("CFFF_API_KEY","DUMMY_KEY_FOR_TEST")
    calls = []

    def fail(self,messages,**kwargs):
        calls.append(1)
        raise error_type("incompatible dependency")

    monkeypatch.setattr(LitellmModel,"_query",fail)
    model = EnvironmentKeyModel(model_name="openai/local-smoke")
    with pytest.raises(error_type):
        model.query([{"role":"user","content":"probe"}])
    assert calls == [1]
