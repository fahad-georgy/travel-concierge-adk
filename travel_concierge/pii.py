"""PII scrubbing and sensitive-data redaction utilities for WanderWise logs, traces, and memory.

Provides:
1. ``PIIRedactor``: Deterministic multi-pattern scrubber converting emails, phone numbers,
   credit/debit card numbers, US Social Security Numbers (SSNs), passport numbers, and
   API/Bearer secrets into structured ``[REDACTED_*]`` tokens, plus recursive
   ``redact_value()`` traversal across nested mappings, sequences, sets, and models.
2. ``CloudDLPRedactorHook`` & ``GoogleCloudDLPStub``: Documented production extension point
   for Google Cloud Sensitive Data Protection (Cloud DLP ``deidentify_content``).
"""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any, Protocol

from pydantic import BaseModel

REDACTED_EMAIL: str = "[REDACTED_EMAIL]"
REDACTED_PHONE: str = "[REDACTED_PHONE]"
REDACTED_CREDIT_CARD: str = "[REDACTED_CREDIT_CARD]"
REDACTED_SSN: str = "[REDACTED_SSN]"
REDACTED_PASSPORT: str = "[REDACTED_PASSPORT]"
REDACTED_SECRET: str = "[REDACTED_SECRET]"

# Keys in mappings whose string values should always be redacted as secrets unless already
# synthetic test placeholders or redaction markers.
_SENSITIVE_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "bearer_token",
        "auth_token",
        "authorization",
        "client_secret",
        "secret",
        "secret_key",
        "password",
        "passwd",
        "private_key",
    }
)

_SENSITIVE_KEY_TOKENS: dict[str, str] = {
    "ssn": REDACTED_SSN,
    "social_security_number": REDACTED_SSN,
    "credit_card": REDACTED_CREDIT_CARD,
    "card_number": REDACTED_CREDIT_CARD,
    "passport": REDACTED_PASSPORT,
    "passport_number": REDACTED_PASSPORT,
    "email": REDACTED_EMAIL,
    "email_address": REDACTED_EMAIL,
    "phone": REDACTED_PHONE,
    "phone_number": REDACTED_PHONE,
}

# 1. API keys, Bearer tokens, OAuth tokens, and key=value secret assignments.
_BEARER_SECRET_RE = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}(?=\s|$|[,;\"')\]}])",
    re.IGNORECASE,
)
_KNOWN_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:"
    r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|ya29\.[0-9A-Za-z._-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|xox[baprs]-[A-Za-z0-9-]{12,}"
    r"|AKIA[0-9A-Z]{16}"
    r")\b"
)
_KEY_VALUE_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"bearer[_-]?token|client[_-]?secret|secret[_-]?key|password|passwd)"
    r"(\s*[:=]\s*)(['\"]?)([^\s,;'\")\]}]{6,})\3"
)

# 2. Email addresses.
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# 3. Credit / debit card sequences (13 to 19 digits separated by single spaces or hyphens).
_CREDIT_CARD_RE = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)

# 4. US Social Security Numbers (formatted NNN-NN-NNNN or explicitly labeled 9-digit SSN).
_SSN_DASHED_RE = re.compile(
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
)
_SSN_LABELED_RE = re.compile(
    r"(?i)(\b(?:ssn|social\s+security(?:\s+number)?)\s*[:#-]?\s*)(\d{3}[ -]?\d{2}[ -]?\d{4}|\d{9})\b"
)

# 5. Passport numbers: labeled passport identifiers plus standard 1-2 uppercase letter + 7-8 digit IDs.
_PASSPORT_LABELED_RE = re.compile(
    r"(?i)(\bpassport(?:\s*(?:no\.?|number|id|#))?\s*[:#-]?\s*)([A-Z0-9]{6,12})\b"
)
_PASSPORT_STANDALONE_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:[A-Z]{1,2}\d{7,8})\b"
)

# 6. Phone numbers: US/North American and E.164 / international formats (avoiding YYYY-MM-DD dates).
_PHONE_US_RE = re.compile(
    r"(?<![\w+-])(?:\+1[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"
)
_PHONE_INTL_RE = re.compile(
    r"(?<![\w])\+?(?=\+)(?:\+\d{1,3}[\s.-]?)(?:\(?\d{1,4}\)?[\s.-]?){2,4}\d{2,4}\b"
)


class CloudDLPRedactorHook(Protocol):
    """Extension protocol for Google Cloud Sensitive Data Protection (Cloud DLP).

    Production deployments on Google Cloud can inject an implementation backed by
    ``google.cloud.dlp_v2.DlpServiceClient.deidentify_content`` to augment deterministic
    regex scrubbing with ML-powered infoType detection (such as ``PERSON_NAME``,
    ``STREET_ADDRESS``, ``PASSPORT``, ``CREDIT_CARD_NUMBER``, and ``AUTH_TOKEN``).
    """

    def deidentify_text(self, text: str) -> str:
        """Return ``text`` with Cloud DLP infoTypes de-identified."""
        ...


class GoogleCloudDLPStub:
    """Documented offline no-op adapter illustrating production Google Cloud DLP wiring.

    Production usage example (outside offline synthetic tests)::

        from google.cloud import dlp_v2

        class CloudDLPRedactor:
            def __init__(self, project_id: str) -> None:
                self._client = dlp_v2.DlpServiceClient()
                self._parent = f"projects/{project_id}/locations/global"

            def deidentify_text(self, text: str) -> str:
                info_types = [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                    {"name": "PASSPORT"},
                    {"name": "AUTH_TOKEN"},
                ]
                response = self._client.deidentify_content(
                    request={
                        "parent": self._parent,
                        "inspect_config": {"info_types": info_types},
                        "deidentify_config": {
                            "info_type_transformations": {
                                "transformations": [
                                    {
                                        "primitive_transformation": {
                                            "replace_with_info_type_config": {}
                                        }
                                    }
                                ]
                            }
                        },
                        "item": {"value": text},
                    }
                )
                return response.item.value
    """

    def __init__(self, project_resource: str = "projects/SYNTHETIC/locations/global") -> None:
        self.project_resource = project_resource

    def deidentify_text(self, text: str) -> str:
        """Return ``text`` unchanged in offline synthetic environments."""
        return text


def _is_preserved_placeholder(value: str) -> bool:
    """Return True if ``value`` is already a ``[REDACTED_*]`` marker or synthetic token."""
    stripped = value.strip()
    return stripped.startswith("SYNTHETIC-") or (
        stripped.startswith("[REDACTED_") and stripped.endswith("]")
    )


class PIIRedactor:
    """Deterministic PII and credential scrubber with recursive payload traversal.

    Scrubs six sensitive categories into explicit tokens:
    - API keys & Bearer credentials -> ``[REDACTED_SECRET]``
    - Email addresses -> ``[REDACTED_EMAIL]``
    - Credit/debit card numbers -> ``[REDACTED_CREDIT_CARD]``
    - Social Security Numbers -> ``[REDACTED_SSN]``
    - Passport numbers -> ``[REDACTED_PASSPORT]``
    - Phone numbers -> ``[REDACTED_PHONE]``
    """

    def __init__(
        self,
        *,
        dlp_hook: CloudDLPRedactorHook | None = None,
    ) -> None:
        """Initialize the PII redactor.

        Args:
            dlp_hook: Optional Google Cloud DLP de-identification hook invoked after
                local regex scrubbing for defense-in-depth in production.
        """
        self.dlp_hook = dlp_hook

    def redact_text(self, text: str) -> str:
        """Scrub all supported PII and credential patterns from ``text``.

        Args:
            text: Raw input string that may contain PII or secrets.

        Returns:
            str: Sanitized string with sensitive spans replaced by ``[REDACTED_*]``.
        """
        if not text:
            return text

        scrubbed = text

        # 1. Secrets & Bearer tokens first (before digit-heavy tokens match card/phone rules).
        scrubbed = _BEARER_SECRET_RE.sub(REDACTED_SECRET, scrubbed)
        scrubbed = _KNOWN_TOKEN_PREFIX_RE.sub(REDACTED_SECRET, scrubbed)
        scrubbed = _KEY_VALUE_SECRET_RE.sub(
            lambda m: (
                m.group(0)
                if _is_preserved_placeholder(m.group(4))
                else f"{m.group(1)}{m.group(2)}{m.group(3)}{REDACTED_SECRET}{m.group(3)}"
            ),
            scrubbed,
        )

        # 2. Email addresses.
        scrubbed = _EMAIL_RE.sub(REDACTED_EMAIL, scrubbed)

        # 3. Credit card numbers (13-19 digits) before shorter phone/passport patterns.
        scrubbed = _CREDIT_CARD_RE.sub(REDACTED_CREDIT_CARD, scrubbed)

        # 4. Social Security Numbers (labeled and NNN-NN-NNNN).
        scrubbed = _SSN_LABELED_RE.sub(rf"\1{REDACTED_SSN}", scrubbed)
        scrubbed = _SSN_DASHED_RE.sub(REDACTED_SSN, scrubbed)

        # 5. Passport numbers (explicitly labeled or 1-2 uppercase letters + 7-8 digits).
        scrubbed = _PASSPORT_LABELED_RE.sub(rf"\1{REDACTED_PASSPORT}", scrubbed)
        scrubbed = _PASSPORT_STANDALONE_RE.sub(REDACTED_PASSPORT, scrubbed)

        # 6. Phone numbers (US and international E.164).
        scrubbed = _PHONE_INTL_RE.sub(REDACTED_PHONE, scrubbed)
        scrubbed = _PHONE_US_RE.sub(REDACTED_PHONE, scrubbed)

        if self.dlp_hook is not None:
            scrubbed = self.dlp_hook.deidentify_text(scrubbed)

        return scrubbed

    def contains_pii(self, text: str) -> bool:
        """Return ``True`` if ``text`` contains any detectable PII or secret pattern."""
        if not isinstance(text, str) or not text:
            return False
        return self.redact_text(text) != text

    def redact_value(self, value: Any) -> Any:
        """Recursively scrub PII and secrets across arbitrary structured Python values.

        Handles strings, dictionaries/mappings (including sensitive key detection),
        lists, tuples, sets, frozensets, and Pydantic ``BaseModel`` instances while
        preserving primitive booleans, numbers, and ``None``.

        Args:
            value: Arbitrary Python value (log payload, span attribute dict, tool args,
                tool result, or preference structure).

        Returns:
            Any: Deeply sanitized copy of ``value`` safe for logging, tracing, or storage.
        """
        if value is None or isinstance(value, (bool, int, float)):
            return value

        if isinstance(value, str):
            return self.redact_text(value)

        if isinstance(value, BaseModel):
            return self.redact_value(value.model_dump())

        if isinstance(value, Mapping):
            sanitized_dict: dict[Any, Any] = {}
            for raw_key, raw_val in value.items():
                clean_key = (
                    self.redact_text(raw_key) if isinstance(raw_key, str) else raw_key
                )
                normalized_key = (
                    raw_key.strip().lower() if isinstance(raw_key, str) else ""
                )
                if (
                    normalized_key in _SENSITIVE_SECRET_KEYS
                    and isinstance(raw_val, str)
                    and raw_val.strip()
                    and not _is_preserved_placeholder(raw_val)
                ):
                    sanitized_dict[clean_key] = REDACTED_SECRET
                elif (
                    normalized_key in _SENSITIVE_KEY_TOKENS
                    and isinstance(raw_val, str)
                    and raw_val.strip()
                    and not _is_preserved_placeholder(raw_val)
                ):
                    sanitized_dict[clean_key] = _SENSITIVE_KEY_TOKENS[normalized_key]
                else:
                    sanitized_dict[clean_key] = self.redact_value(raw_val)
            return sanitized_dict

        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)

        if isinstance(value, list):
            return [self.redact_value(item) for item in value]

        if isinstance(value, frozenset):
            return frozenset(self.redact_value(item) for item in value)

        if isinstance(value, set):
            return {self.redact_value(item) for item in value}

        return value


DEFAULT_PII_REDACTOR: PIIRedactor = PIIRedactor()


def redact_pii_text(text: str) -> str:
    """Convenience wrapper scrubbing ``text`` with ``DEFAULT_PII_REDACTOR``."""
    return DEFAULT_PII_REDACTOR.redact_text(text)


def redact_pii_value(value: Any) -> Any:
    """Convenience wrapper recursively scrubbing ``value`` with ``DEFAULT_PII_REDACTOR``."""
    return DEFAULT_PII_REDACTOR.redact_value(value)
