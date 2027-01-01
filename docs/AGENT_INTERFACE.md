# Agent Interface

RAGEval is designed to be operated directly by a coding agent (Claude Code, Codex, Antigravity, Cursor) inside a developer's workspace.

## Discovery

Start with:

```bash
rageval manifest
```

This returns the full workflow, exit codes, and Pydantic-generated JSON Schemas for all three JSONL contracts:
- `GoldenCase` (input golden dataset)
- `RunEntry` (output dumped by the developer's RAG pipeline)
- `AnswerReview` (answer evaluations written by the developer's coding model)

## Error Contract

On failure, `rageval` prints a single JSON object to `stderr` and exits non-zero:

```json
{"code": "validation_error", "message": "...", "suggestion": "..."}
```

| Exit Code | Meaning |
| --- | --- |
| `0` | Success |
| `2` | Validation error (bad arguments, schema mismatch, invalid spans, frozen overwrite) |
| `3` | Unexpected runtime error |
| `4` | File or document not found |

## Agent Skill

Copy or symlink [skills/rageval/SKILL.md](../skills/rageval/SKILL.md) into your agent's skills directory (for example `.agents/skills/rageval/SKILL.md`) to give your coding model the complete decision procedure for golden dataset authoring, retrieval/reranking diagnostics, A/B testing, and answer review.
