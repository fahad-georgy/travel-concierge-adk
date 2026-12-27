"""Unit and static-verification tests for Milestone 5 (Secrets, Evals, IaC, & CI/CD)."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import re

import pytest

from evals.run_eval import (
    DEFAULT_GOLDEN_DATASET_PATH,
    load_golden_dataset,
    main as run_eval_cli,
    run_evaluation_suite,
)
from travel_concierge.observability import get_structured_logger
from travel_concierge.secrets import (
    SecretConfigurationError,
    SecretManagerClient,
    format_secret_version_path,
    get_secret,
)

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

_HARDCODED_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("openai_or_stripe_key", re.compile(r"\bsk-(?:proj-|live-)?[A-Za-z0-9_-]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
)

_SCANNED_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".json", ".tf", ".tfvars", ".example", ".yml", ".yaml", ".md", ".toml", ".txt"}
)
_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", ".pytest_cache", ".terraform"}
)


@dataclass
class _StubSecretPayload:
    data: bytes


@dataclass
class _StubSecretResponse:
    payload: _StubSecretPayload


class _StubSecretManagerGCPClient:
    """In-memory stub simulating Google Cloud SecretManagerServiceClient."""

    def __init__(self, secrets_by_resource: dict[str, bytes]) -> None:
        self.secrets_by_resource = secrets_by_resource
        self.requested_names: list[str] = []

    def access_secret_version(self, *, request: dict[str, str]) -> _StubSecretResponse:
        name = request["name"]
        self.requested_names.append(name)
        if name not in self.secrets_by_resource:
            raise KeyError(f"Secret version not found: {name}")
        return _StubSecretResponse(
            payload=_StubSecretPayload(data=self.secrets_by_resource[name])
        )


class TestSecretManagerAndRepoHygiene:
    """Verify SecretManagerClient resolution, zero secret logging, and clean repo scan."""

    def test_format_secret_version_path_and_validation(self) -> None:
        path = format_secret_version_path(
            "wanderwise-prod-01",
            "wanderwise-external-api-config",
            "latest",
        )
        assert (
            path
            == "projects/wanderwise-prod-01/secrets/wanderwise-external-api-config/versions/latest"
        )

        with pytest.raises(SecretConfigurationError, match="project_id"):
            format_secret_version_path("", "my-secret")

        with pytest.raises(SecretConfigurationError, match="secret_name"):
            format_secret_version_path("my-proj", "   ")

    def test_secret_manager_client_resolves_from_gcp_and_never_logs_raw_secret(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw_secret_value = "confidential-partner-endpoint-token-9988"
        expected_resource = (
            "projects/demo-gcp-proj/secrets/partner-api-secret/versions/latest"
        )
        stub_gcp = _StubSecretManagerGCPClient(
            {expected_resource: raw_secret_value.encode("utf-8")}
        )
        log_buf = io.StringIO()
        monkeypatch.setattr(
            "travel_concierge.secrets.logger",
            get_structured_logger("wanderwise.test.secrets", stream=log_buf),
        )

        client = SecretManagerClient(
            project_id="demo-gcp-proj",
            use_secret_manager=True,
            gcp_client=stub_gcp,
            environ={},
        )
        resolved = get_secret("partner-api-secret", required=True, client=client)

        assert resolved == raw_secret_value
        assert stub_gcp.requested_names == [expected_resource]
        assert raw_secret_value not in log_buf.getvalue()

    def test_secret_manager_falls_back_to_env_and_raises_on_missing_required(self) -> None:
        env = {
            "GOOGLE_CLOUD_PROJECT": "local-dev-proj",
            "WANDERWISE_USE_SECRET_MANAGER": "false",
            "WANDERWISE_PARTNER_TOKEN": "local-dev-placeholder-value",
        }
        client = SecretManagerClient(environ=env)

        assert (
            get_secret(
                "wanderwise-partner-token",
                env_var="WANDERWISE_PARTNER_TOKEN",
                required=True,
                client=client,
            )
            == "local-dev-placeholder-value"
        )

        # Optional missing secret returns None without raising.
        assert (
            get_secret(
                "nonexistent-optional-secret",
                env_var="MISSING_OPTIONAL_VAR",
                required=False,
                client=client,
            )
            is None
        )

        # Required missing secret raises safe SecretConfigurationError.
        with pytest.raises(SecretConfigurationError, match="MISSING_REQUIRED_VAR"):
            get_secret(
                "critical-prod-secret",
                env_var="MISSING_REQUIRED_VAR",
                required=True,
                client=client,
            )

    def test_zero_hardcoded_api_keys_or_credentials_across_entire_repository(
        self,
    ) -> None:
        env_example = REPO_ROOT / ".env.example"
        assert env_example.exists()
        env_text = env_example.read_text(encoding="utf-8")
        assert "GOOGLE_CLOUD_PROJECT=your-gcp-project-id" in env_text
        assert "WANDERWISE_USE_SECRET_MANAGER=true" in env_text
        assert not (REPO_ROOT / ".env").exists()

        scanned_count = 0
        violations: list[str] = []

        for file_path in sorted(REPO_ROOT.rglob("*")):
            if not file_path.is_file():
                continue
            if any(part in _EXCLUDED_DIRS for part in file_path.parts):
                continue
            if (
                file_path.suffix not in _SCANNED_EXTENSIONS
                and file_path.name != ".env.example"
            ):
                continue

            scanned_count += 1
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            rel = file_path.relative_to(REPO_ROOT)
            for rule_name, pattern in _HARDCODED_SECRET_PATTERNS:
                match = pattern.search(content)
                if match:
                    violations.append(f"{rel}: matched {rule_name}")

        assert scanned_count >= 20
        assert violations == []


class TestGoldenRegressionEvaluationSuite:
    """Verify golden_dataset.json schema integrity and 100% pass rate in run_eval.py."""

    def test_golden_dataset_covers_all_required_categories(self) -> None:
        dataset = load_golden_dataset(DEFAULT_GOLDEN_DATASET_PATH)
        cases = dataset["cases"]
        assert len(cases) >= 10

        ids = [case["id"] for case in cases]
        assert len(ids) == len(set(ids)), "Golden eval case IDs must be unique."

        categories = {case["category"] for case in cases}
        assert categories == {
            "tool_trajectory",
            "error_recovery",
            "guardrail_security",
            "hitl_workflow",
            "pii_redaction",
            "model_routing",
        }
        for case in cases:
            assert isinstance(case.get("description"), str) and case["description"]
            assert isinstance(case.get("input"), dict)
            assert isinstance(case.get("expected"), dict)

    async def test_run_evaluation_suite_achieves_100_percent_pass_rate(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        report = await run_evaluation_suite(min_pass_rate=1.0)
        assert report["total_cases"] >= 10
        assert report["failed_cases"] == 0
        assert report["overall_pass_rate"] == 1.0
        assert report["threshold_met"] is True
        for cat_metrics in report["category_scores"].values():
            assert cat_metrics["pass_rate"] == 1.0

        # Verify CLI runner writes valid JSON report to stdout and file and returns exit code 0.
        out_file = tmp_path / "eval_report.json"
        # Run CLI in a worker thread since current test is already inside an active event loop.
        import asyncio

        exit_code = await asyncio.to_thread(
            run_eval_cli,
            ["--min-pass-rate", "1.0", "--output", str(out_file)],
        )
        assert exit_code == 0
        captured = capsys.readouterr()
        parsed_stdout = json.loads(captured.out)
        parsed_file = json.loads(out_file.read_text(encoding="utf-8"))
        assert parsed_stdout["threshold_met"] is True
        assert parsed_file["overall_pass_rate"] == 1.0


class TestTerraformAndCiCdConfiguration:
    """Verify Terraform IaC files and GitHub Actions workflow declare expected resources."""

    def test_terraform_files_declare_apis_least_privilege_iam_and_secret_manager(
        self,
    ) -> None:
        tf_dir = REPO_ROOT / "terraform"
        expected_files = (
            "versions.tf",
            "variables.tf",
            "main.tf",
            "outputs.tf",
            "terraform.tfvars.example",
        )
        for filename in expected_files:
            assert (tf_dir / filename).is_file(), f"Missing terraform/{filename}"

        combined_tf = "\n".join(
            (tf_dir / f).read_text(encoding="utf-8")
            for f in ("versions.tf", "variables.tf", "main.tf", "outputs.tf")
        )

        # Provider & required GCP APIs
        assert 'source  = "hashicorp/google"' in combined_tf
        for api in (
            "aiplatform.googleapis.com",
            "secretmanager.googleapis.com",
            "run.googleapis.com",
            "cloudtrace.googleapis.com",
            "logging.googleapis.com",
            "artifactregistry.googleapis.com",
        ):
            assert api in combined_tf, f"Missing required GCP API {api} in Terraform"

        # Dedicated least-privilege runtime SA and scoped IAM roles
        assert "wanderwise-agent-sa" in combined_tf
        for role in (
            "roles/aiplatform.user",
            "roles/secretmanager.secretAccessor",
            "roles/logging.logWriter",
            "roles/cloudtrace.agent",
        ):
            assert role in combined_tf, f"Missing IAM role {role} in Terraform"
        assert "roles/owner" not in combined_tf
        assert "roles/editor" not in combined_tf

        # Secret Manager secret container + Cloud Run v2 + Artifact Registry, zero secret_data
        assert 'resource "google_secret_manager_secret"' in combined_tf
        assert "secret_data" not in combined_tf
        assert 'resource "google_artifact_registry_repository"' in combined_tf
        assert 'resource "google_cloud_run_v2_service"' in combined_tf
        assert "secret_key_ref" in combined_tf

    def test_github_actions_ci_workflow_runs_pytest_evals_and_terraform_checks(
        self,
    ) -> None:
        ci_file = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci_file.is_file()
        ci_text = ci_file.read_text(encoding="utf-8")

        assert "pytest tests/ -v" in ci_text
        assert "python -m evals.run_eval" in ci_text
        assert "terraform fmt -check" in ci_text
        assert "terraform -chdir=terraform validate" in ci_text
