"""Secure runtime secret resolution via Google Cloud Secret Manager with local env fallback.

Implements Pillar 5 secret hygiene for WanderWise:
1. ``SecretManagerClient``: Resolves secrets from Google Cloud Secret Manager using canonical
   ``projects/{project_id}/secrets/{secret_name}/versions/{version}`` resource paths when
   ``WANDERWISE_USE_SECRET_MANAGER=true`` (via ``google-cloud-secret-manager``), falling
   back cleanly to environment variables for local development and offline CI testing.
2. ``get_secret``: Convenience helper that **never** logs or echoes raw secret payloads and
   raises ``SecretConfigurationError`` with safe remediation guidance when a required secret
   is unconfigured.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import os
from typing import Any, Protocol

from travel_concierge.observability import get_structured_logger

logger = get_structured_logger("travel_concierge.secrets")

USE_SECRET_MANAGER_ENV_VAR: str = "WANDERWISE_USE_SECRET_MANAGER"
GCP_PROJECT_ENV_VAR: str = "GOOGLE_CLOUD_PROJECT"
FALLBACK_GCP_PROJECT_ENV_VAR: str = "GCP_PROJECT"
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class SecretConfigurationError(RuntimeError):
    """Raised when a required secret cannot be resolved from Secret Manager or environment."""


class SecretManagerServiceProtocol(Protocol):
    """Minimal structural interface matching ``SecretManagerServiceClient``."""

    def access_secret_version(self, *, request: dict[str, str]) -> Any:
        """Fetch a secret version payload from Google Cloud Secret Manager."""
        ...


def format_secret_version_path(
    project_id: str,
    secret_name: str,
    version: str = "latest",
) -> str:
    """Build a canonical Google Cloud Secret Manager version resource path.

    Args:
        project_id: Google Cloud project identifier (e.g., ``"my-gcp-project"``).
        secret_name: Secret Manager secret identifier (e.g., ``"wanderwise-partner-api"``).
        version: Secret version identifier; defaults to ``"latest"``.

    Returns:
        str: Resource name formatted as
        ``projects/{project_id}/secrets/{secret_name}/versions/{version}``.

    Raises:
        SecretConfigurationError: If ``project_id``, ``secret_name``, or ``version`` is blank.
    """
    clean_project = (project_id or "").strip()
    clean_secret = (secret_name or "").strip()
    clean_version = (version or "").strip()
    if not clean_project:
        raise SecretConfigurationError(
            "Cannot construct Secret Manager path without a non-empty GCP project_id "
            f"(set {GCP_PROJECT_ENV_VAR})."
        )
    if not clean_secret:
        raise SecretConfigurationError(
            "Cannot construct Secret Manager path with an empty secret_name."
        )
    if not clean_version:
        raise SecretConfigurationError(
            "Cannot construct Secret Manager path with an empty version."
        )
    return f"projects/{clean_project}/secrets/{clean_secret}/versions/{clean_version}"


def _default_env_var_name(secret_name: str) -> str:
    """Convert a kebab/snake secret identifier into an uppercase env var name."""
    return secret_name.strip().upper().replace("-", "_").replace(".", "_")


def _load_gcp_secret_manager_client() -> SecretManagerServiceProtocol | None:
    """Lazily instantiate ``google.cloud.secretmanager.SecretManagerServiceClient`` if installed."""
    try:
        sm_module = importlib.import_module("google.cloud.secretmanager")
        client_cls = getattr(sm_module, "SecretManagerServiceClient", None)
        if client_cls is None:
            return None
        return client_cls()
    except ImportError:
        return None


class SecretManagerClient:
    """Runtime secret resolver backed by Google Cloud Secret Manager + environment fallback.

    Resolution order:
    1. When ``use_secret_manager`` is enabled (``WANDERWISE_USE_SECRET_MANAGER=true``) and
       ``project_id`` is configured, queries Google Cloud Secret Manager at
       ``projects/{project_id}/secrets/{secret_name}/versions/{version}``.
    2. Falls back to reading ``env_var`` (or ``SECRET_NAME`` normalized to uppercase) from
       the process environment for local development and deterministic CI tests.
    3. Never logs, returns in error messages, or exposes raw secret values.
    """

    def __init__(
        self,
        *,
        project_id: str | None = None,
        use_secret_manager: bool | None = None,
        gcp_client: SecretManagerServiceProtocol | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the secret resolver.

        Args:
            project_id: Optional GCP project ID override; falls back to
                ``GOOGLE_CLOUD_PROJECT`` or ``GCP_PROJECT``.
            use_secret_manager: Explicit toggle for Secret Manager lookups; defaults to
                checking whether ``WANDERWISE_USE_SECRET_MANAGER`` is truthy.
            gcp_client: Optional pre-configured ``SecretManagerServiceClient`` (or test stub).
            environ: Optional environment mapping override for isolated unit tests.
        """
        self._environ: Mapping[str, str] = environ if environ is not None else os.environ
        resolved_project = (
            project_id
            if project_id is not None
            else (
                self._environ.get(GCP_PROJECT_ENV_VAR)
                or self._environ.get(FALLBACK_GCP_PROJECT_ENV_VAR)
            )
        )
        self.project_id: str | None = (
            resolved_project.strip()
            if isinstance(resolved_project, str) and resolved_project.strip()
            else None
        )

        if use_secret_manager is not None:
            self.use_secret_manager: bool = use_secret_manager
        else:
            raw_flag = self._environ.get(USE_SECRET_MANAGER_ENV_VAR, "false")
            self.use_secret_manager = raw_flag.strip().lower() in _TRUTHY_ENV_VALUES

        self._gcp_client: SecretManagerServiceProtocol | None = gcp_client

    def build_secret_version_path(
        self,
        secret_name: str,
        version: str = "latest",
    ) -> str:
        """Return ``projects/{project_id}/secrets/{secret_name}/versions/{version}``."""
        if not self.project_id:
            raise SecretConfigurationError(
                f"GCP project_id is required to build Secret Manager path for '{secret_name}'. "
                f"Set {GCP_PROJECT_ENV_VAR} or pass project_id explicitly."
            )
        return format_secret_version_path(
            self.project_id,
            secret_name,
            version=version,
        )

    def _fetch_from_secret_manager(
        self,
        secret_name: str,
        version: str,
    ) -> str | None:
        """Attempt to fetch ``secret_name`` from Google Cloud Secret Manager safely."""
        if not self.project_id:
            logger.warning(
                "Secret Manager enabled without GCP project_id; falling back to environment.",
                extra={
                    "secret_name": secret_name,
                    "source": "secret_manager_skipped",
                },
            )
            return None

        resource_name = self.build_secret_version_path(secret_name, version=version)
        client = self._gcp_client or _load_gcp_secret_manager_client()
        if client is None:
            logger.info(
                "google-cloud-secret-manager package unavailable; falling back to environment.",
                extra={
                    "secret_name": secret_name,
                    "resource_path": resource_name,
                    "source": "secret_manager_unavailable",
                },
            )
            return None

        self._gcp_client = client
        try:
            response = client.access_secret_version(request={"name": resource_name})
            payload = getattr(response, "payload", None)
            raw_bytes = getattr(payload, "data", None)
            if isinstance(raw_bytes, bytes):
                decoded = raw_bytes.decode("utf-8").strip()
            elif isinstance(raw_bytes, str):
                decoded = raw_bytes.strip()
            else:
                decoded = ""

            if decoded:
                logger.info(
                    "Resolved secret metadata via Google Cloud Secret Manager.",
                    extra={
                        "secret_name": secret_name,
                        "version": version,
                        "source": "secret_manager",
                    },
                )
                return decoded
        except Exception as exc:
            logger.warning(
                "Secret Manager lookup failed; attempting environment fallback.",
                extra={
                    "secret_name": secret_name,
                    "version": version,
                    "error_type": type(exc).__name__,
                    "source": "secret_manager_error",
                },
            )
        return None

    def get_secret(
        self,
        secret_name: str,
        env_var: str | None = None,
        *,
        required: bool = False,
        version: str = "latest",
        default: str | None = None,
    ) -> str | None:
        """Resolve ``secret_name`` without ever logging or exposing its secret value.

        Args:
            secret_name: Logical secret name in Google Cloud Secret Manager.
            env_var: Optional environment variable fallback name; defaults to
                ``secret_name`` converted to ``UPPER_SNAKE_CASE``.
            required: When ``True``, raises ``SecretConfigurationError`` if no non-empty
                value can be resolved.
            version: Secret Manager version alias (defaults to ``"latest"``).
            default: Optional non-sensitive fallback default when ``required=False``.

        Returns:
            str | None: Resolved secret string, or ``None`` when optional and unset.

        Raises:
            SecretConfigurationError: If ``secret_name`` is blank or ``required=True``
            and no value was found.
        """
        clean_name = (secret_name or "").strip()
        if not clean_name:
            raise SecretConfigurationError("secret_name must be a non-empty string.")

        target_env_var = (env_var or "").strip() or _default_env_var_name(clean_name)

        if self.use_secret_manager:
            sm_value = self._fetch_from_secret_manager(clean_name, version=version)
            if sm_value:
                return sm_value

        env_candidate = self._environ.get(target_env_var)
        if not env_candidate and target_env_var != clean_name:
            env_candidate = self._environ.get(clean_name)

        if isinstance(env_candidate, str) and env_candidate.strip():
            logger.info(
                "Resolved secret metadata via environment fallback.",
                extra={
                    "secret_name": clean_name,
                    "env_var": target_env_var,
                    "source": "environment",
                },
            )
            return env_candidate.strip()

        if isinstance(default, str) and default.strip():
            return default.strip()

        if required:
            raise SecretConfigurationError(
                f"Required secret '{clean_name}' is not configured. Provision "
                f"'projects/<project_id>/secrets/{clean_name}/versions/{version}' in "
                f"Google Cloud Secret Manager (with {USE_SECRET_MANAGER_ENV_VAR}=true) "
                f"or set the '{target_env_var}' environment variable locally."
            )

        return None


def get_secret(
    secret_name: str,
    env_var: str | None = None,
    required: bool = False,
    *,
    version: str = "latest",
    default: str | None = None,
    client: SecretManagerClient | None = None,
) -> str | None:
    """Resolve ``secret_name`` via ``SecretManagerClient`` without logging secret values.

    Args:
        secret_name: Secret Manager identifier (e.g., ``"wanderwise-partner-api-config"``).
        env_var: Environment variable name used as local fallback.
        required: Raise ``SecretConfigurationError`` when ``True`` and secret is missing.
        version: Secret Manager version tag. Defaults to ``"latest"``.
        default: Optional fallback string when ``required=False``.
        client: Optional pre-configured ``SecretManagerClient`` instance.

    Returns:
        str | None: Resolved secret string or ``None``.
    """
    active_client = client if client is not None else SecretManagerClient()
    return active_client.get_secret(
        secret_name,
        env_var=env_var,
        required=required,
        version=version,
        default=default,
    )
