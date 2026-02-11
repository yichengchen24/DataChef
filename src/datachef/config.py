from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Dict, Optional


@dataclass
class ModelEndpoint:
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    max_concurrency: Optional[int] = None


@dataclass
class DataVerifierConfig:
    model: Optional[str] = None
    max_concurrency: int = 50
    max_tokens: int = 8192
    temperature: float = 0.0
    top_p: float = 0.95
    try_num: int = 3


@dataclass
class Settings:
    default_base_url: Optional[str] = None
    default_api_key: Optional[str] = None
    planner_default_model: Optional[str] = None
    coder_default_model: Optional[str] = None
    model_endpoints: Dict[str, ModelEndpoint] = field(default_factory=dict)
    code_verifier_python_bin: Optional[str] = None
    data_verifier: DataVerifierConfig = field(default_factory=DataVerifierConfig)


_SETTINGS_LOCK = Lock()
_SETTINGS_CACHE: Optional[Settings] = None


def _find_config_path() -> Optional[Path]:
    env_path = os.getenv("DATACHEF_CONFIG")
    if env_path:
        return Path(env_path)
    cwd_path = Path.cwd() / "datachef.config.json"
    if cwd_path.exists():
        return cwd_path
    module_path = Path(__file__).resolve()
    repo_root = module_path.parents[2] if len(module_path.parents) > 2 else module_path.parent
    repo_path = repo_root / "datachef.config.json"
    if repo_path.exists():
        return repo_path
    return None


def _load_config_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_model_endpoints(raw: dict) -> Dict[str, ModelEndpoint]:
    endpoints: Dict[str, ModelEndpoint] = {}
    if not isinstance(raw, dict):
        return endpoints
    for name, value in raw.items():
        if isinstance(value, dict):
            endpoints[str(name)] = ModelEndpoint(
                base_url=value.get("base_url"),
                api_key=value.get("api_key"),
                max_concurrency=value.get("max_concurrency"),
            )
    return endpoints


def _load_data_verifier(raw: dict) -> DataVerifierConfig:
    if not isinstance(raw, dict):
        return DataVerifierConfig()
    return DataVerifierConfig(
        model=raw.get("model", DataVerifierConfig.model),
        max_concurrency=raw.get("max_concurrency", DataVerifierConfig.max_concurrency),
        max_tokens=raw.get("max_tokens", DataVerifierConfig.max_tokens),
        temperature=raw.get("temperature", DataVerifierConfig.temperature),
        top_p=raw.get("top_p", DataVerifierConfig.top_p),
        try_num=raw.get("try_num", DataVerifierConfig.try_num),
    )


def get_settings() -> Settings:
    global _SETTINGS_CACHE
    if _SETTINGS_CACHE is not None:
        return _SETTINGS_CACHE
    with _SETTINGS_LOCK:
        if _SETTINGS_CACHE is not None:
            return _SETTINGS_CACHE
        data: dict = {}
        path = _find_config_path()
        if path and path.exists():
            try:
                data = _load_config_file(path)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON config at {path}: {e}") from e

        settings = Settings(
            default_base_url=data.get("default_base_url"),
            default_api_key=data.get("default_api_key"),
            planner_default_model=data.get("planner_default_model"),
            coder_default_model=data.get("coder_default_model"),
            model_endpoints=_load_model_endpoints(data.get("model_endpoints")),
            code_verifier_python_bin=data.get("code_verifier_python_bin"),
            data_verifier=_load_data_verifier(data.get("data_verifier", {})),
        )

        # Environment overrides for common fields.
        env_default_base_url = os.getenv("DATACHEF_DEFAULT_BASE_URL")
        if env_default_base_url:
            settings.default_base_url = env_default_base_url
        env_default_api_key = os.getenv("DATACHEF_DEFAULT_API_KEY") or os.getenv("OPENAI_API_KEY")
        if env_default_api_key:
            settings.default_api_key = env_default_api_key
        env_planner_model = os.getenv("DATACHEF_PLANNER_MODEL")
        if env_planner_model:
            settings.planner_default_model = env_planner_model
        env_coder_model = os.getenv("DATACHEF_CODER_MODEL")
        if env_coder_model:
            settings.coder_default_model = env_coder_model
        env_python_bin = os.getenv("DATACHEF_CODE_VERIFIER_PYTHON_BIN")
        if env_python_bin:
            settings.code_verifier_python_bin = env_python_bin

        _SETTINGS_CACHE = settings
        return settings


def resolve_model_endpoint(model: str) -> Optional[ModelEndpoint]:
    settings = get_settings()
    if model in settings.model_endpoints:
        return settings.model_endpoints[model]
    # Fallback: longest substring match for convenience.
    candidates = [key for key in settings.model_endpoints if key and key in model]
    if not candidates:
        return None
    best = max(candidates, key=len)
    return settings.model_endpoints.get(best)
