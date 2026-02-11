import json
import os
from pathlib import Path
from typing import Dict, Any, Optional

from pydantic import AliasPath, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _find_datachef_config_path() -> Optional[Path]:
    env_path = os.getenv("DATACHEF_CONFIG")
    if env_path:
        candidate = Path(env_path)
        if candidate.exists():
            return candidate
    cwd_path = Path.cwd() / "datachef.config.json"
    if cwd_path.exists():
        return cwd_path
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "datachef.config.json"
        if candidate.exists():
            return candidate
    return None


def _load_datachef_config_raw() -> Dict[str, Any]:
    try:
        path = _find_datachef_config_path()
        if not path or not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_from_datachef() -> Dict[str, Any]:
    """Single source of truth: datachef settings + model_endpoints. aidp block is flat."""
    data: Dict[str, Any] = {}
    raw = _load_datachef_config_raw()
    aidp_cfg = raw.get("aidp", {}) if isinstance(raw, dict) else {}

    try:
        from datachef.config import get_settings, resolve_model_endpoint
        ds = get_settings()

        # base endpoint fallback
        data["openai"] = {
            "api_key": ds.default_api_key or "",
            "base_url": ds.default_base_url or "https://api.openai.com/v1",
        }

        # model params: prefer explicit aidp flat keys, else coder/planner defaults
        model_name = aidp_cfg.get("model") or ds.coder_default_model or ds.planner_default_model or "qwen3-next-80b"
        temperature = aidp_cfg.get("temperature", 0.7)
        top_p = aidp_cfg.get("top_p", 0.95)
        max_tokens = aidp_cfg.get("max_tokens", 32768)
        max_concurrency = aidp_cfg.get("max_concurrency", 32)

        data["model"] = {
            "name": model_name,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "max_concurrency": max_concurrency,
        }

        ep = resolve_model_endpoint(model_name)
        if ep:
            if ep.base_url:
                data["openai"]["base_url"] = ep.base_url
            if ep.api_key:
                data["openai"]["api_key"] = ep.api_key
            if ep.max_concurrency is not None:
                data["model"]["max_concurrency"] = ep.max_concurrency

    except Exception:
        # fall back to aidp flat block only
        data["openai"] = {
            "api_key": aidp_cfg.get("api_key", ""),
            "base_url": aidp_cfg.get("base_url", "https://api.openai.com/v1"),
        }
        data["model"] = {
            "name": aidp_cfg.get("model", "qwen3-next-80b"),
            "temperature": aidp_cfg.get("temperature", 0.7),
            "top_p": aidp_cfg.get("top_p", 0.95),
            "max_tokens": aidp_cfg.get("max_tokens", 32768),
            "max_concurrency": aidp_cfg.get("max_concurrency", 32),
        }

    return data


def _config_source() -> Dict[str, Any]:
    """Aggregate settings sources: datachef config first, then env, then defaults."""
    data: Dict[str, Any] = {}
    data = _deep_update(data, _load_from_datachef())
    return data


class Settings(BaseSettings):
    # openai-compatible endpoint (resolved from datachef model_endpoints/defaults)
    openai_api_key: str = Field("", alias=AliasPath("openai", "api_key"))
    openai_base_url: str = Field("https://api.openai.com/v1", alias=AliasPath("openai", "base_url"))

    # model defaults for aidp tools
    model_name: str = Field("qwen3-next-80b", alias=AliasPath("model", "name"))
    model_temperature: float = Field(0.7, alias=AliasPath("model", "temperature"))
    model_top_p: float = Field(0.95, alias=AliasPath("model", "top_p"))
    model_max_tokens: int = Field(32768, alias=AliasPath("model", "max_tokens"))
    model_max_concurrency: int = Field(32, alias=AliasPath("model", "max_concurrency"))

    model_config = SettingsConfigDict(case_sensitive=False)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls, 
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return (
            _config_source,
            env_settings,
            init_settings,
            dotenv_settings,
            file_secret_settings,
        )


settings = Settings()
