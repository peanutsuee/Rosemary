"""Configuration management for Rosemary."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from rosemary.time_utils import DEFAULT_DAY_CUTOFF, DEFAULT_TZ, get_zoneinfo, parse_day_cutoff

# Empirical cosine similarity floors per embedding model family (lowercase keys).
# Matched by exact normalized name, basename (after '/'), or longest substring match.
EMBEDDING_FLOOR_CALIBRATION: dict[str, float] = {
    "gemini-embedding-2": 0.61,
    "gemini-embedding-exp": 0.61,
    "text-embedding-004": 0.55,
    "bge-m3": 0.45,
    "bge-large-zh-v1.5": 0.52,
    "bge-base-zh-v1.5": 0.50,
    "bge-small-zh-v1.5": 0.50,
    "text-embedding-3-small": 0.30,
    "text-embedding-3-large": 0.35,
    "text-embedding-ada-002": 0.72,
    "qwen3-embedding-8b": 0.45,
    "qwen3-embedding-4b": 0.45,
    "qwen3-embedding-0.6b": 0.45,
    "bce-embedding-base_v1": 0.48,
    "m3e-base": 0.55,
    "nomic-embed-text": 0.50,
}

_CALIBRATION_KEYS_DESC: tuple[str, ...] = tuple(
    sorted(EMBEDDING_FLOOR_CALIBRATION.keys(), key=len, reverse=True)
)


@dataclass(frozen=True)
class LLMSlotConfig:
    """Resolved OpenAI-compatible configuration for a specific LLM slot."""

    base_url: str
    api_key: str
    model: str

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)


@dataclass(frozen=True)
class VectorFloorResolution:
    """Result of resolving the cosine similarity floor for a given embedding model."""

    threshold: float | None
    calibrated: bool
    source: Literal["explicit", "calibrated_table", "uncalibrated"]
    model_name: str | None = None
    matched_calibration_key: str | None = None


def lookup_calibrated_vector_floor(model_name: str | None) -> tuple[str, float] | None:
    """Look up an empirically calibrated cosine floor for `model_name`.

    Normalizes case/whitespace, checks exact full name and basename after '/',
    then performs longest-key substring matching against EMBEDDING_FLOOR_CALIBRATION.
    """
    if not isinstance(model_name, str):
        return None
    normalized = model_name.strip().lower()
    if not normalized:
        return None

    basename = normalized.rsplit("/", 1)[-1].strip()
    for candidate in (normalized, basename):
        if candidate in EMBEDDING_FLOOR_CALIBRATION:
            return candidate, EMBEDDING_FLOOR_CALIBRATION[candidate]

    for key in _CALIBRATION_KEYS_DESC:
        if key in basename or key in normalized:
            return key, EMBEDDING_FLOOR_CALIBRATION[key]
    return None

_ENV_MAP: dict[str, tuple[str, ...]] = {
    "db_path": ("ROSEMARY_DB_PATH", "DB_PATH"),
    "user_tz": ("ROSEMARY_USER_TZ", "USER_TZ"),
    "day_cutoff": ("ROSEMARY_DAY_CUTOFF", "DAY_CUTOFF"),
    "auth_tokens": ("ROSEMARY_AUTH_TOKENS", "AUTH_TOKENS", "ROSEMARY_AUTH_TOKEN", "AUTH_TOKEN"),
    "llm_base_url": ("ROSEMARY_LLM_BASE_URL", "LLM_BASE_URL"),
    "llm_api_key": ("ROSEMARY_LLM_API_KEY", "LLM_API_KEY"),
    "llm_model": ("ROSEMARY_LLM_MODEL", "LLM_MODEL"),
    "gate_llm_base_url": ("ROSEMARY_GATE_LLM_BASE_URL", "GATE_LLM_BASE_URL"),
    "gate_llm_api_key": ("ROSEMARY_GATE_LLM_API_KEY", "GATE_LLM_API_KEY"),
    "gate_llm_model": ("ROSEMARY_GATE_LLM_MODEL", "GATE_LLM_MODEL"),
    "summary_llm_base_url": ("ROSEMARY_SUMMARY_LLM_BASE_URL", "SUMMARY_LLM_BASE_URL"),
    "summary_llm_api_key": ("ROSEMARY_SUMMARY_LLM_API_KEY", "SUMMARY_LLM_API_KEY"),
    "summary_llm_model": ("ROSEMARY_SUMMARY_LLM_MODEL", "SUMMARY_LLM_MODEL"),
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
    "recall_hook_gate_enabled": (
        "ROSEMARY_RECALL_HOOK_GATE_ENABLED",
        "RECALL_HOOK_GATE_ENABLED",
    ),
    "recall_hook_gate_timeout_seconds": (
        "ROSEMARY_RECALL_HOOK_GATE_TIMEOUT_SECONDS",
        "RECALL_HOOK_GATE_TIMEOUT_SECONDS",
    ),
    "conflict_detection_enabled": (
        "ROSEMARY_CONFLICT_DETECTION_ENABLED",
        "CONFLICT_DETECTION_ENABLED",
    ),
    "conflict_min_similarity": (
        "ROSEMARY_CONFLICT_MIN_SIMILARITY",
        "CONFLICT_MIN_SIMILARITY",
    ),
    "wake_include_conflicts": (
        "ROSEMARY_WAKE_INCLUDE_CONFLICTS",
        "WAKE_INCLUDE_CONFLICTS",
    ),
    "trusted_proxy_ips": (
        "ROSEMARY_TRUSTED_PROXY_IPS",
        "TRUSTED_PROXY_IPS",
    ),
    "mcp_stateless_http": (
        "ROSEMARY_MCP_STATELESS_HTTP",
        "MCP_STATELESS_HTTP",
    ),
    "response_seal": (
        "ROSEMARY_RESPONSE_SEAL",
        "RESPONSE_SEAL",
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

    # v1.1 dual-slot optional overrides (smoothly fall back to llm_* when omitted)
    gate_llm_base_url: str = Field(default="")
    gate_llm_api_key: str = Field(default="")
    gate_llm_model: str = Field(default="")

    summary_llm_base_url: str = Field(default="")
    summary_llm_api_key: str = Field(default="")
    summary_llm_model: str = Field(default="")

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

    # /recall-hook companion LLM gate settings (v1.1)
    recall_hook_gate_enabled: bool = Field(default=True)
    recall_hook_gate_timeout_seconds: float = Field(default=6.0)

    # Conflict detection switch & configurable vector candidate threshold
    conflict_detection_enabled: bool = Field(default=True)
    conflict_min_similarity: float = Field(default=0.68)
    wake_include_conflicts: bool = Field(default=False)

    # Explicitly trusted reverse-proxy IPs / CIDRs for X-Forwarded-For (empty = ignore XFF)
    trusted_proxy_ips: list[str] = Field(default_factory=list)

    # MCP Streamable HTTP stateless mode (set true behind remote proxies/connectors)
    mcp_stateless_http: bool = Field(default=False)

    # Optional response seal appended to wake dynamic_text & recall response (empty = disabled)
    response_seal: str = Field(default="")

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
        "gate_llm_base_url",
        "gate_llm_api_key",
        "gate_llm_model",
        "summary_llm_base_url",
        "summary_llm_api_key",
        "summary_llm_model",
        "embed_base_url",
        "embed_api_key",
        "embed_model",
        "backup_token",
        "response_seal",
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

    @field_validator(
        "embedded_worker_poll_interval",
        "embedded_worker_maintenance_interval",
        "recall_hook_gate_timeout_seconds",
    )
    @classmethod
    def _validate_positive_interval(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("interval/timeout settings must be > 0")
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

    @property
    def min_vector_similarity_is_explicit(self) -> bool:
        """Return True iff `min_vector_similarity` was explicitly supplied via constructor or env."""
        return "min_vector_similarity" in self.model_fields_set

    def resolve_gate_llm_config(self) -> LLMSlotConfig:
        """Resolve the gate/classification LLM slot, smoothly falling back to `llm_*`.

        Never leaks `llm_api_key` to a differently configured `gate_llm_base_url`.
        """
        sub_url = self.gate_llm_base_url.strip().rstrip("/")
        main_url = self.llm_base_url.strip().rstrip("/")
        base_url = self.gate_llm_base_url or self.llm_base_url
        if (bool(sub_url) and sub_url != main_url) or (
            "gate_llm_api_key" in self.model_fields_set and bool(sub_url)
        ):
            api_key = self.gate_llm_api_key
        else:
            api_key = self.gate_llm_api_key or self.llm_api_key
        model = self.gate_llm_model or self.llm_model
        return LLMSlotConfig(base_url=base_url, api_key=api_key, model=model)

    def resolve_summary_llm_config(self) -> LLMSlotConfig:
        """Resolve the summary/writing LLM slot, smoothly falling back to `llm_*`.

        Never leaks `llm_api_key` to a differently configured `summary_llm_base_url`.
        """
        sub_url = self.summary_llm_base_url.strip().rstrip("/")
        main_url = self.llm_base_url.strip().rstrip("/")
        base_url = self.summary_llm_base_url or self.llm_base_url
        if (bool(sub_url) and sub_url != main_url) or (
            "summary_llm_api_key" in self.model_fields_set and bool(sub_url)
        ):
            api_key = self.summary_llm_api_key
        else:
            api_key = self.summary_llm_api_key or self.llm_api_key
        model = self.summary_llm_model or self.llm_model
        return LLMSlotConfig(base_url=base_url, api_key=api_key, model=model)

    def resolve_llm_slot(
        self,
        slot: Literal["default", "gate", "summary"] = "default",
    ) -> LLMSlotConfig:
        """Resolve configuration for the requested LLM slot ('default', 'gate', or 'summary')."""
        if slot == "gate":
            return self.resolve_gate_llm_config()
        if slot == "summary":
            return self.resolve_summary_llm_config()
        return LLMSlotConfig(
            base_url=self.llm_base_url,
            api_key=self.llm_api_key,
            model=self.llm_model,
        )

    def resolve_vector_similarity_floor(
        self,
        model_name: str | None = None,
        *,
        explicit_override: float | None = None,
    ) -> VectorFloorResolution:
        """Resolve cosine similarity floor and calibration state for `model_name`.

        Precedence:
        1. Explicit per-call override (`explicit_override`) -> calibrated=True, source='explicit'
        2. Explicitly configured `min_vector_similarity` (via env or kwargs) -> calibrated=True, source='explicit'
        3. Calibration table match for `model_name` (or `self.embed_model`) -> calibrated=True, source='calibrated_table'
        4. Uncalibrated fallback -> calibrated=False, threshold=None, source='uncalibrated'
           (signals retrieval layer to use vectors only for RRF ranking, never admitting candidates alone).
        """
        eff_model_raw = model_name if model_name is not None else self.embed_model
        eff_model = eff_model_raw.strip() if isinstance(eff_model_raw, str) and eff_model_raw.strip() else None

        if explicit_override is not None:
            return VectorFloorResolution(
                threshold=float(explicit_override),
                calibrated=True,
                source="explicit",
                model_name=eff_model,
                matched_calibration_key=None,
            )

        if self.min_vector_similarity_is_explicit:
            return VectorFloorResolution(
                threshold=float(self.min_vector_similarity),
                calibrated=True,
                source="explicit",
                model_name=eff_model,
                matched_calibration_key=None,
            )

        if eff_model is not None:
            hit = lookup_calibrated_vector_floor(eff_model)
            if hit is not None:
                matched_key, calibrated_floor = hit
                return VectorFloorResolution(
                    threshold=calibrated_floor,
                    calibrated=True,
                    source="calibrated_table",
                    model_name=eff_model,
                    matched_calibration_key=matched_key,
                )

        return VectorFloorResolution(
            threshold=None,
            calibrated=False,
            source="uncalibrated",
            model_name=eff_model,
            matched_calibration_key=None,
        )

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
