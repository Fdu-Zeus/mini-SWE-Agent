import os
from pathlib import Path

from openai import APIError

from minisweagent.models.litellm_model import LitellmModel


class EnvironmentKeyModel(LitellmModel):
    """Resolve credentials only at request time, outside serialized model configuration."""

    abort_exceptions = LitellmModel.abort_exceptions + [Exception]

    def __init__(self, *, api_key_env: str = "CFFF_API_KEY", api_key_file: str = "", **kwargs):
        if "api_key" in kwargs.get("model_kwargs", {}):
            raise ValueError("Use api_key_env; never store an API key in YAML")
        model_kwargs = dict(kwargs.get("model_kwargs", {}))
        if model_kwargs.get("num_retries", 0) != 0:
            raise ValueError("Bounded experiment requests require num_retries=0")
        kwargs["model_kwargs"] = model_kwargs | {"num_retries": 0}
        self.api_key_env = api_key_env
        self.api_key_file = api_key_file
        super().__init__(**kwargs)

    def _query(self, messages: list[dict], **kwargs):
        key = os.getenv(self.api_key_env, "")
        if not key and self.api_key_file:
            path = Path(self.api_key_file).expanduser()
            if path.stat().st_mode & 0o077:
                raise PermissionError("API key file must be readable only by its owner")
            key = path.read_text().strip()
        if not key:
            raise ValueError("API credential missing; set the configured environment variable or protected key file")
        try:
            return super()._query(messages, api_key=key, **kwargs)
        except APIError as error:
            error.message = str(error).replace(key, "[REDACTED]")
            error.args = (error.message,)
            raise
