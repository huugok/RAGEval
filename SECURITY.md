# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in RAGEval / Ival, please report it responsibly:

- **Do not open a public GitHub issue** for unpatched vulnerabilities.
- Use **GitHub Private Vulnerability Reporting** (`Security` tab -> `Report a vulnerability`) on `huugok/RAGEval` (or contact the maintainer directly if private reporting is unavailable).
- Include reproduction steps, affected component/version, and potential impact.

We aim to acknowledge reports within 72 hours and provide a fix or mitigation plan as quickly as possible.

---

## Threat Model & Deployment Assumptions

RAGEval / Ival is designed as a **local developer and agent evaluation tool**, not a multi-tenant public SaaS API.

### Important Security Limitations

1. **Unauthenticated HTTP API:**
   - The FastAPI server (`rageval serve` / `uvicorn rageval.api.app:app`) has **no built-in authentication or authorization**.
   - **Never expose the HTTP API directly to the public internet or untrusted networks.** Bind to `127.0.0.1` locally or place it behind an authenticated reverse proxy with strict network controls.

2. **Outbound HTTP / SSRF Surface:**
   - The `http` RAG adapter, `HttpReranker`, `CohereReranker`, and `openai-compatible` providers make outbound HTTP requests to user-configured URLs (`retrieve_url`, `generate_url`, `health_url`, `base_url`).
   - Schemes are restricted to `http`/`https` without embedded credentials, and redirects are not followed by default. However, **private/loopback/metadata IPs are not blocked** because local RAG services commonly run on `127.0.0.1` or private VPCs. Do not allow untrusted callers to submit arbitrary URLs to a shared server.

3. **Server-Side Filesystem & Environment Variable Access:**
   - API endpoints such as `POST /ingest`, `POST /evaluate`, `POST /v1/datasets`, and `POST /v1/systems` accept filesystem paths (`source_dir`, `dataset`, `corpus`) and `api_key_env` environment variable names.
   - Only run the HTTP server in trusted single-tenant environments where callers are authorized to access those local directories and environment variables.

4. **Secret Handling:**
   - Never place raw API keys in `SystemSpec`, `ModelSpec`, YAML catalogs, or CLI flags. Always use `api_key_env` referencing an environment variable.
   - `Settings.public_dict()`, `structlog` processors, and `HTTPSystemAdapter._public_model_spec()` strip credential fields before logging or forwarding specs.
