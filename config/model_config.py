"""Environment-based configuration for OpenAI-compatible endpoints.

No endpoint or credential used in the paper is stored in this repository.
Set the variables documented in ``.env.example`` before online generation.
"""

from __future__ import annotations

import os


def _integer(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _floating(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


MODEL_CONFIG = {
    "openai_compatible": {
        "api_url": os.getenv("RS_MODEL_BASE_URL", "http://127.0.0.1:8000/v1"),
        "model_name": os.getenv("RS_MODEL_NAME", "model"),
        "max_tokens": _integer("RS_MODEL_MAX_TOKENS", 8192),
        "temperature": _floating("RS_MODEL_TEMPERATURE", 1.2),
    }
}

JUDGE_MODEL_CONFIG = {
    "api_url": os.getenv("RS_JUDGE_BASE_URL", "http://127.0.0.1:8001/v1"),
    "api_key": os.getenv("RS_JUDGE_API_KEY", "EMPTY"),
    "model_name": os.getenv("RS_JUDGE_MODEL_NAME", "judge-model"),
    "max_tokens": _integer("RS_JUDGE_MAX_TOKENS", 16),
    "temperature": _floating("RS_JUDGE_TEMPERATURE", 0.0),
    "timeout": _integer("RS_JUDGE_TIMEOUT", 120),
}

INFERENCE_CONFIG = {
    "max_retries": _integer("RS_MAX_RETRIES", 3),
    "max_workers": _integer("RS_MAX_WORKERS", 8),
    "api_key": os.getenv("RS_MODEL_API_KEY", "EMPTY"),
    "timeout": _integer("RS_MODEL_TIMEOUT", 600),
    "save_frequency": -1,
    "save_failed_items": False,
    "auto_resume": True,
}
