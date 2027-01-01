# Security Policy

## Reporting a vulnerability

If you discover a security vulnerability in RAGEval, please report it responsibly:

- **Do not open a public GitHub issue** for unpatched vulnerabilities.
- Use **GitHub Private Vulnerability Reporting** (`Security` tab -> `Report a vulnerability`) on `huugok/RAGEval`.
- Include reproduction steps, affected version, and potential impact.

We aim to acknowledge reports within 72 hours and provide a fix or mitigation plan promptly.

---

## Threat model and security boundaries

RAGEval is a **local, offline CLI and Python library** with a single runtime dependency (`pydantic`).

- **No network I/O:** RAGEval makes zero outbound HTTP requests and exposes no listening server or database daemon.
- **No subprocess execution or API credentials:** RAGEval never invokes external binaries or reads/stores LLM API keys.
- **Corpus boundary enforcement:** `load_corpus_documents` walks only supported text files under the requested corpus root and ignores symlinks whose resolved target escapes that root.
- **Immutable frozen datasets:** `rageval dataset freeze` refuses to overwrite an already frozen directory and writes SHA-256 hashes to `manifest.json`.
- **Client data hygiene:** Keep private corpora, run outputs, and answer review bundles out of public git repositories.
