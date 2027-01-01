# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in RAGEval / Ival, please report it responsibly:

- **Do not open a public GitHub issue** for unpatched vulnerabilities.
- Use **GitHub Private Vulnerability Reporting** (`Security` tab -> `Report a vulnerability`) on `huugok/RAGEval` (or contact the maintainer directly if private reporting is unavailable).
- Include reproduction steps, affected component/version, and potential impact.

We aim to acknowledge reports within 72 hours and provide a fix or mitigation plan as quickly as possible.

---

## Threat Model & Deployment Assumptions

RAGEval / Ival is a **local CLI developer and agent evaluation tool**. It does not expose a built-in HTTP server or database daemon.

### Important Security Boundaries

1. **Outbound HTTP / SSRF Surface:**
   - The `http` RAG adapter, `HttpReranker`, `CohereReranker`, and `openai-compatible` providers make outbound HTTP requests to user-configured URLs (`retrieve_url`, `generate_url`, `health_url`, `base_url`).
   - Schemes are restricted to `http`/`https` without embedded credentials, and redirects are not followed by default. However, **private/loopback/metadata IPs are not blocked** because local RAG services commonly run on `127.0.0.1`. Only register trusted endpoints.

2. **Local Filesystem & Subprocess Execution:**
   - Corpus walking ignores symlinks escaping the corpus root.
   - `ClaudeCLIJudgeExecutor` executes `claude -p` without `shell=True`, strips `ANTHROPIC_API_KEY`, and rejects option-like (`-...`) model/effort arguments.

3. **Secret Handling:**
   - Never place raw API keys in `SystemSpec`, `ModelSpec`, YAML catalogs, or CLI flags. Always use `api_key_env` referencing an environment variable.
   - `Settings.public_dict()`, `structlog` processors, and `HTTPSystemAdapter._public_model_spec()` strip credential fields before logging or forwarding specs.
