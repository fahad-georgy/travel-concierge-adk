# WanderWise — Synthetic Multi-Agent Smart Travel Concierge (Google ADK)

**WanderWise** is a production-grade, strictly synthetic multi-agent travel concierge built on the **Google Agent Development Kit (ADK)**. It demonstrates end-to-end **AgentOps** engineering across tool contracts, persistent session & long-term traveler memory, strategic Pro/Flash model routing, defense-in-depth guardrails with Human-in-the-Loop (HITL) booking approval, PII-scrubbed structured JSON logging + OpenTelemetry distributed tracing, and automated CI/CD + Google Cloud Terraform IaC.

> **Synthetic Sandbox Notice:** All airlines, flight numbers (`WW-*`), hotel properties (`HTL-*`), fares, and confirmation codes (`WW-CONF-*`) across New York (`JFK`), Tokyo (`NRT`), London (`LHR`), and Paris (`CDG`) are 100% fictional in-memory simulations. WanderWise never books live inventory, stores real payment cards, or contains hardcoded credentials.

---

## Problem & Solution

Planning multi-leg travel requires balancing durable traveler preferences (seat choice, dietary needs, hotel style, target budget), live constraint validation, cost arithmetic, and high-stakes financial execution—all without leaking PII or blowing context/token budgets.

WanderWise solves this with a hierarchical **Coordinator + Specialist** architecture:
- **Lead Coordinator (`gemini-2.5-pro`)** handles high-ambiguity trip synthesis, recalls/saves user-isolated long-term preferences, and delegates bounded tasks.
- **Read-Only Search & Budget Specialist (`gemini-2.5-flash`)** executes Pydantic-validated flight searches, hotel searches, and itemized budget calculations (including 14% occupancy tax and contingency reserves) at ~75–85% lower token cost and low P95 latency.
- **Booking Specialist (`gemini-2.5-flash`)** enforces itinerary consistency and pauses execution via ADK `ToolContext.request_confirmation` (`ResumabilityConfig(is_resumable=True)`) whenever a booking exceeds **$500.00 USD**, backed by deterministic **$10,000.00 USD** policy ceilings.

---

## Architecture

```mermaid
flowchart TD
    User(["Traveler (User)"]) --> App["WanderWise ADK App<br/>(EventsCompactionConfig + ResumabilityConfig)"]

    subgraph Plugins["App-Wide ADK Plugins"]
        Guardrails["WanderWiseGuardrailPlugin<br/>Prompt-Injection Block · $10k Cap · Output Self-Eval<br/>(Model Armor Hook)"]
        Obs["WanderWiseObservabilityPlugin<br/>JSON Intent/Outcome Logs · Linked OTel Spans<br/>(PIIRedactor + Cloud DLP Hook)"]
    end

    App --> Plugins
    Plugins --> Coord["wanderwise_coordinator<br/>Model: gemini-2.5-pro (Planning Tier)"]

    Coord -->|Recall / Save| MemTools["Preference Memory Tools<br/>user:pref:* State + Async SQLite Store"]
    Coord -->|Delegate Research| SearchAgent["search_specialist_agent<br/>Model: gemini-2.5-flash (Execution Tier)"]
    Coord -->|Delegate Approved Booking| BookAgent["booking_specialist_agent<br/>Model: gemini-2.5-flash (Execution Tier)"]

    SearchAgent --> SearchTools["Read-Only Synthetic Tools<br/>search_synthetic_flights<br/>search_synthetic_hotels<br/>calculate_trip_budget_estimate"]
    BookAgent --> BookTool["submit_synthetic_booking_request<br/>Auto-Approve <= $500 · HITL Gate > $500"]

    MemTools -.->|asyncio.create_task + PIIRedactor| SQLite[("SQLite / Cloud SQL<br/>Sessions & Isolated Memory")]
    Obs -.-> CloudOps["Cloud Logging (JSON) & Cloud Trace (OTel)"]
```

---

## AgentOps Rubric Map (All 5 Pillars)

| Pillar | Capability | Implementation Files | Verification |
| :--- | :--- | :--- | :--- |
| **Pillar 1: Tool Design** | Rich ADK docstrings, strict Pydantic v2 input/output schemas (`extra="forbid"`), zero raw exceptions, and structured `ToolErrorResponse` with actionable `recovery_hint` self-correction | `travel_concierge/schemas.py`<br/>`travel_concierge/tools.py` | `tests/test_tools.py` |
| **Pillar 2: Context & Memory** | Constitution system prompts, persistent SQLite/Cloud SQL `DatabaseSessionService`, sliding-window `EventsCompactionConfig`, non-blocking `asyncio.create_task` consolidation, and `user_id`-isolated `AsyncTravelerMemoryStore` | `travel_concierge/prompts.py`<br/>`travel_concierge/memory.py`<br/>`travel_concierge/app_config.py` | `tests/test_memory.py` |
| **Pillar 3: Orchestration & Logic** | Coordinator + Specialist least-privilege tool scoping, Pro vs. Flash `ModelRouter`, `WanderWiseGuardrailPlugin` (input injection defense, `$10,000` booking cap, output self-eval, Model Armor hook), and `$500` HITL confirmation gate | `travel_concierge/agent.py`<br/>`travel_concierge/routing.py`<br/>`travel_concierge/guardrails.py`<br/>`travel_concierge/app_config.py` | `tests/test_orchestration.py` |
| **Pillar 4: Observability & Tracing** | `PIIRedactor` (`[REDACTED_*]` + Cloud DLP hook) integrated into logs, spans, and SQLite memory; `JsonLogFormatter` with zero bare `print()` calls; `WanderWiseObservabilityPlugin` capturing `phase="intent"` & `phase="outcome"` (`latency_ms`) in linked parent/child OpenTelemetry spans | `travel_concierge/pii.py`<br/>`travel_concierge/observability.py`<br/>`travel_concierge/memory.py` | `tests/test_observability.py` |
| **Pillar 5: Infrastructure & CI/CD** | Google Cloud Secret Manager (`SecretManagerClient` + env fallback), 14-case golden regression suite (`evals/`), least-privilege Terraform IaC (`terraform/`), and GitHub Actions CI (`.github/workflows/ci.yml`) | `travel_concierge/secrets.py`<br/>`evals/golden_dataset.json`<br/>`evals/run_eval.py`<br/>`terraform/*.tf`<br/>`.github/workflows/ci.yml` | `tests/test_infrastructure.py`<br/>`python -m evals.run_eval` |

---

## Quickstart (Local Development & Verification)

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

For local interactive runs against Vertex AI Gemini models, authenticate with **Application Default Credentials (ADC)** instead of downloading service account keys:
```bash
gcloud auth application-default login
```

### 2. Run the Full Unit & Integration Test Suite (Milestones 1–5)
```bash
.venv/bin/pytest tests/ -v
```

### 3. Run the Deterministic Golden Regression Evaluation Suite
```bash
.venv/bin/python -m evals.run_eval --min-pass-rate 1.0
```

### 4. Launch Locally with ADK CLI (Optional Interactive UI)
```bash
.venv/bin/adk web
```

---

## Cloud Deployment & Secret Hygiene

### 1. Provision Infrastructure with Terraform (`terraform/`)
WanderWise includes modular Google Cloud Terraform templates that enable required GCP APIs (`aiplatform`, `secretmanager`, `run`, `cloudtrace`, `logging`, `artifactregistry`), create a dedicated least-privilege runtime service account (`wanderwise-agent-sa`), provision a Secret Manager container (`google_secret_manager_secret`), and configure Artifact Registry + Cloud Run v2:

```bash
cd terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with your target GCP project_id

terraform init
terraform validate
terraform plan -out=tfplan
terraform apply tfplan
```

### 2. Populate Runtime Secrets Out-of-Band (Google Cloud Secret Manager)
Secret values are **never** stored in `.tf` files, `.tfvars`, or Git history. Add secret versions directly to Google Cloud Secret Manager:

```bash
printf "synthetic-partner-config-v1" | gcloud secrets versions add wanderwise-external-api-config \
  --project="your-gcp-project-id" \
  --data-file=-
```

At runtime on Cloud Run (`WANDERWISE_USE_SECRET_MANAGER=true`), `SecretManagerClient` (`travel_concierge/secrets.py`) resolves `projects/{project_id}/secrets/{secret_name}/versions/latest` using the attached `wanderwise-agent-sa` identity (`roles/secretmanager.secretAccessor`).

### 3. Deploy with Google Agents CLI / ADK CLI
You can also bootstrap and deploy the agent directly using the **Google Agents CLI** (`google-agents-cli`) or ADK deployment tooling:

```bash
# Interactive project, IAM, and deployment setup via Google Agents CLI
uvx google-agents-cli setup

# Deploy the WanderWise ADK agent service to Cloud Run / Vertex AI Agent Engine
agents-cli deploy \
  --project "your-gcp-project-id" \
  --region "us-central1" \
  --service-name "wanderwise-concierge" \
  --app "travel_concierge"
```

---

## Repository Structure

```text
travel-concierge-adk/
├── .env.example                  # Safe placeholder configuration (zero credentials)
├── .github/workflows/ci.yml      # CI pipeline: secret scan, pytest, golden evals, terraform validate
├── evals/
│   ├── golden_dataset.json       # 14 curated golden regression cases across 6 categories
│   └── run_eval.py               # Deterministic evaluation harness enforcing 100% pass threshold
├── terraform/
│   ├── versions.tf               # Terraform >= 1.5 & hashicorp/google provider constraints
│   ├── variables.tf              # Parameterized project, region, image, and secret IDs
│   ├── main.tf                   # GCP APIs, wanderwise-agent-sa IAM, Secret Manager, Cloud Run v2
│   ├── outputs.tf                # Service Account, Secret ID, Artifact Registry, & Cloud Run outputs
│   └── terraform.tfvars.example  # Placeholder variable values
├── tests/
│   ├── test_tools.py             # Milestone 1: Pydantic schemas, tool sorting, & recovery hints
│   ├── test_memory.py            # Milestone 2: Persistent sessions, compaction, & isolated memory
│   ├── test_orchestration.py     # Milestone 3: Multi-agent hierarchy, routing, guardrails, & HITL
│   ├── test_observability.py     # Milestone 4: PII redactor, JSON logs, & linked OTel spans
│   └── test_infrastructure.py    # Milestone 5: Secret Manager, repo scan, golden evals, & IaC/CI
└── travel_concierge/
    ├── __init__.py               # Public package exports
    ├── agent.py                  # Root Coordinator (Pro) + Search & Booking Specialists (Flash)
    ├── app_config.py             # create_wanderwise_app wiring Compaction, HITL, Guardrails, & Obs
    ├── guardrails.py             # Prompt-injection defense, $10k policy cap, & Model Armor hook
    ├── memory.py                 # DatabaseSessionService + user_id-isolated SQLite memory store
    ├── observability.py          # JsonLogFormatter, OpenTelemetry setup, & ObservabilityPlugin
    ├── pii.py                    # PIIRedactor ([REDACTED_*]) + Google Cloud DLP hook
    ├── prompts.py                # Structured constitution system prompts per agent role
    ├── routing.py                # Strategic FinOps/latency ModelRouter (Pro vs. Flash)
    ├── schemas.py                # Strict Pydantic v2 input/output/error contracts
    ├── secrets.py                # SecretManagerClient + get_secret with safe env fallback
    └── tools.py                  # Strictly synthetic flight, hotel, budget, & HITL booking tools
```
