"""Settings from the environment (`.env` in compose)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Everything configurable. Secrets have no defaults."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    database_url: str = Field("", description="libpq URL of the role this process runs as")
    catalog_path: Path = Path("config/catalog.yaml")
    pricing_path: Path = Path("config/pricing.yaml")
    keys_dir: Path = Path("/keys")

    # API keys are stored as HMAC-SHA256(pepper, secret). Empty: generated into keys_dir on first start.
    key_pepper: str = Field("", repr=False)

    # limits
    max_body_bytes: int = 1_000_000
    auth_failures_per_minute: int = 30  # per client address, before any key lookup
    max_messages: int = 256
    default_rpm: int = 600
    tenant_rpm: int = 3000
    max_concurrent_per_key: int = 64

    # resilience
    breaker_failures: int = 5
    breaker_window_s: float = 30.0
    breaker_open_s: float = 15.0
    retry_base_delay_s: float = 0.2

    # caching
    embed_dim: int = 384
    cache_max_entries_per_tenant: int = 50_000

    # shadow traffic
    shadow_concurrency: int = 8

    # budget reservations expire after this long if a gateway dies before settling them
    reservation_ttl_s: int = 300

    # background writer
    log_flush_interval_s: float = 0.5
    log_batch_size: int = 500

    # admin UI (single sign-on through OpenID Connect)
    admin_public_url: str = "http://127.0.0.1:8761"
    admin_oidc_issuer: str = "http://127.0.0.1:8762"
    admin_oidc_internal_url: str = ""  # how the admin service reaches the IdP, if not at the issuer URL
    admin_oidc_client_secret: str = Field("", repr=False)  # empty: read from idp_dir/oidc-client-secret
    admin_session_secret: str = Field("", repr=False)  # empty: generated into keys_dir
    idp_dir: Path = Path("/idp")

    # observability
    otel_exporter_otlp_endpoint: str = ""
    otel_service_name: str = "lcp-gateway"
    log_level: str = "INFO"
    log_format: str = "json"
