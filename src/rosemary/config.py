"""Configuration management for Rosemary."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from rosemary.time_utils import DEFAULT_DAY_CUTOFF, DEFAULT_TZ, get_zoneinfo, parse_day_cutoff

_ENV_MAP: dict[str, tuple[str, ...]] = {
    "db_path": ("ROSEMARY_DB_PATH", "DB_PATH"),
    "user_tz": ("ROSEMARY_USER_TZ", "USER_TZ"),
    "day_cutoff": ("ROSEMARY_DAY_CUTOFF", "DAY_CUTOFF"),
    "auth_tokens": ("ROSEMARY_AUTH_TOKENS", "AUTH_TOKENS", "ROSEMARY_AUTH_TOKEN", "AUTH_TOKEN"),
    "llm_base_url": ("ROSEMARY_LLM_BASE_URL", "LLM_BASE_URL"),
    "llm_api_key": ("ROSEMARY_LLM_API_KEY", "LLM_API_KEY"),
    "llm_model": ("ROSEMARY_LLM_MODEL", "LLM_MODEL"),
    "embed_base_url": ("ROSEMARY_EMBED_BASE_URL", "EMBED_BASE_URL"),
    "embed_api_key": ("ROSEMARY_EMBED_API_KEY", "EMBED_API_KEY"),
    "embed_model": ("ROSEMARY_EMBED_MODEL", "EMBED_MODEL"),
    "sensitive_wordlist_path": ("ROSEMARY_SENSITIVE_WORDLIST_PATH", "SENSITIVE_WORDLIST_PATH"),
    "allow_external_dark_derivation": (
        "ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION",
        "ALLOW_EXTERNAL_DARK_DERIVATION",
    ),
    "wake_flashback_probability": (
        "ROSEMARY_WAKE_FLASHBACK_PROBABILITY",
        "WAKE_FLASHBACK_PROBABILITY",
    ),
    "trash_retention_days": ("ROSEMARY_TRASH_RETENTION_DAYS", "TRASH_RETENTION_DAYS"),
    "backup_monitor_enabled": ("ROSEMARY_BACKUP_MONITOR_ENABLED", "BACKUP_MONITOR_ENABLED"),
    "backup_alert_hours": ("ROSEMARY_BACKUP_ALERT_HOURS", "BACKUP_ALERT_HOURS"),
    "backup_endpoint_enabled": ("ROSEMARY_BACKUP_ENDPOINT_ENABLED", "BACKUP_ENDPOINT_ENABLED"),
    "backup_token": ("ROSEMARY_BACKUP_TOKEN", "BACKUP_TOKEN"),
    "embedded_worker_enabled": (
        "ROSEMARY_EMBEDDED_WORKER",
        "EMBEDDED_WORKER",
        "ROSEMARY_EMBEDDED_WORKER_ENABLED",
        "EMBEDDED_WORKER_ENABLED",
    ),
    "embedded_worker_poll_interval": (
        "ROSEMARY_EMBEDDED_WORKER_POLL_INTERVAL",
        "EMBEDDED_WORKER_POLL_INTERVAL",
    ),
    "embedded_worker_maintenance_interval": (
        "ROSEMARY_EMBEDDED_WORKER_MAINTENANCE_INTERVAL",
        "EMBEDDED_WORKER_MAINTENANCE_INTERVAL",
    ),
    "worker_stale_job_timeout_seconds": (
        "ROSEMARY_WORKER_STALE_JOB_TIMEOUT_SECONDS",
        "WORKER_STALE_JOB_TIMEOUT_SECONDS",
    ),
    "min_vector_similarity": (
        "ROSEMARY_MIN_VECTOR_SIMILARITY",
        "MIN_VECTOR_SIMILARITY",
    ),
    "conflict_detection_enabled": (
        "ROSEMARY_CONFLICT_DETECTION_ENABLED",
        "CONFLICT_DETECTION_ENABLED",
    ),
    "conflict_min_similarity": (
        "ROSEMARY_CONFLICT_MIN_SIMILARITY",
        "CONFLICT_MIN_SIMILARITY",
    ),
    "trusted_proxy_ips": (
        "ROSEMARY_TRUSTED_PROXY_IPS",
        "TRUSTED_PROXY_IPS",
    ),
}


class RosemaryConfig(BaseModel):
    """Runtime configuration for Rosemary.

    Supports loading from environment variables or explicit overrides.
    Never embeds hardcoded secrets and never enforces vendor-specific API key prefixes.
    """

    db_path: Path = Field(default=Path("data/rosemary.db"))
    user_tz: str = Field(default=DEFAULT_TZ)
    day_cutoff: str = Field(default=DEFAULT_DAY_CUTOFF)
    auth_tokens: list[str] = Field(default_factory=list)

    # OpenAI-compatible LLM configuration (provider-agnostic, no key prefix checks)
    llm_base_url: str = Field(default="")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="")

    # OpenAI-compatible Embedding configuration (provider-agnostic, no key prefix checks)
    embed_base_url: str = Field(default="")
    embed_api_key: str = Field(default="")
    embed_model: str = Field(default="")

    sensitive_wordlist_path: Path | None = Field(default=None)
    allow_external_dark_derivation: bool = Field(default=True)
    wake_flashback_probability: float = Field(default=0.0)
    trash_retention_days: int = Field(default=30)

    # Backup monitoring & optional remote hot-backup endpoint (disabled by default)
    backup_monitor_enabled: bool = Field(default=False)
    backup_alert_hours: int = Field(default=48)
    backup_endpoint_enabled: bool = Field(default=False)
    backup_token: str = Field(default="")

    # Embedded single-container background worker & zombie job recovery
    embedded_worker_enabled: bool = Field(default=True)
    embedded_worker_poll_interval: float = Field(default=5.0)
    embedded_worker_maintenance_interval: float = Field(default=300.0)
    worker_stale_job_timeout_seconds: int = Field(default=900)

    # Retrieval vector similarity floor (strictly permits 0-recall below threshold)
    min_vector_similarity: float = Field(default=0.45)

    # Conflict detection switch & configurable vector candidate threshold
    conflict_detection_enabled: bool = Field(default=True)
    conflict_min_similarity: float = Field(default=0.68)

    # Explicitly trusted reverse-proxy IPs / CIDRs for X-Forwarded-For (empty = ignore XFF)
    trusted_proxy_ips: list[str] = Field(default_factory=list)

    @field_validator("user_tz")
    @classmethod
    def _validate_user_tz(cls, value: str) -> str:
        cleaned = value.strip()
        get_zoneinfo(cleaned)
        return cleaned

    @field_validator("day_cutoff")
    @classmethod
    def _validate_day_cutoff(cls, value: str) -> str:
        cleaned = value.strip()
        parse_day_cutoff(cleaned)
        return cleaned

    @field_validator("auth_tokens", "trusted_proxy_ips", mode="before")
    @classmethod
    def _parse_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw_items = value.split(",")
        elif isinstance(value, (list, tuple, set)):
            raw_items = [str(item) for item in value]
        else:
            raise TypeError(f"Expected list[str] or comma-separated str, got {type(value).__name__}")

        seen: set[str] = set()
        items: list[str] = []
        for item in raw_items:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                items.append(cleaned)
        return items

    @field_validator("sensitive_wordlist_path", mode="before")
    @classmethod
    def _parse_wordlist_path(cls, value: Any) -> Path | None:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            return Path(cleaned) if cleaned else None
        if isinstance(value, Path):
            return value
        raise TypeError(f"sensitive_wordlist_path must be Path, str, or None, got {type(value).__name__}")

    @field_validator(
        "llm_base_url",
        "llm_api_key",
        "llm_model",
        "embed_base_url",
        "embed_api_key",
        "embed_model",
        "backup_token",
        mode="before",
    )
    @classmethod
    def _strip_optional_str(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("wake_flashback_probability")
    @classmethod
    def _validate_wake_flashback_probability(cls, value: float) -> float:
        if value < 0.0 or value > 1.0:
            raise ValueError("wake_flashback_probability must be between 0.0 and 1.0")
        return float(value)

    @field_validator("trash_retention_days")
    @classmethod
    def _validate_retention_days(cls, value: int) -> int:
        if value < 1:
            raise ValueError("trash_retention_days must be >= 1")
        return value

    @field_validator("backup_alert_hours")
    @classmethod
    def _validate_backup_alert_hours(cls, value: int) -> int:
        if value < 1:
            raise ValueError("backup_alert_hours must be >= 1")
        return value

    @field_validator("embedded_worker_poll_interval", "embedded_worker_maintenance_interval")
    @classmethod
    def _validate_positive_interval(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("embedded worker intervals must be > 0")
        return float(value)

    @field_validator("worker_stale_job_timeout_seconds")
    @classmethod
    def _validate_stale_job_timeout(cls, value: int) -> int:
        if value < 1:
            raise ValueError("worker_stale_job_timeout_seconds must be >= 1")
        return value

    @field_validator("min_vector_similarity", "conflict_min_similarity")
    @classmethod
    def _validate_cosine_threshold(cls, value: float) -> float:
        if value < -1.0 or value > 1.0:
            raise ValueError("cosine similarity threshold must be between -1.0 and 1.0")
        return float(value)

    @property
    def day_cutoff_delta(self) -> timedelta:
        """Return day_cutoff as a timedelta."""
        return parse_day_cutoff(self.day_cutoff)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> RosemaryConfig:
        """Build RosemaryConfig from environment variables with optional explicit overrides."""
        source = os.environ if environ is None else environ
        data: dict[str, Any] = {}

        for field_name, env_keys in _ENV_MAP.items():
            for env_key in env_keys:
                if env_key in source and source[env_key] != "":
                    data[field_name] = source[env_key]
                    break

        data.update(overrides)
        return cls(**data)
