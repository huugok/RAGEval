# Agent interface

Ival exposes a machine-first JSON CLI (`ival`) and HTTP API (`/v1/*`).
CLI commands emit JSON to `stdout` and errors to `stderr` (except `ival tui`,
which renders an interactive terminal UI or formatted snapshot with `--print`).
Note that project/dataset curation, `diagnose`, `judge calibrate`, `sweep`,
and `tui` are currently CLI-only; see [API_REFERENCE.md](API_REFERENCE.md) for
the exact `/v1/*` HTTP endpoints.

## CLI (`ival`)

```bash
ival manifest
ival projects init soporte-acme --corpus ~/docs/acme --language es
ival datasets migrate --input datasets/golden/queries.jsonl --output datasets/golden/v2.jsonl
ival systems register --id my-rag --name "My RAG" --kind http \
  --capability model_override \
  --config-json '{"retrieve_url":"http://host/retrieve","generate_url":"http://host/generate","api_key_env":"MY_RAG_KEY"}'
ival systems health my-rag
ival corpus ingest soporte-acme
ival datasets synthesize soporte-acme --n 250 --dry-run
ival datasets synthesize soporte-acme --n 250 --max-cost-usd 3
ival datasets validate soporte-acme
ival datasets review soporte-acme
ival datasets review soporte-acme --decisions-json '[{"id":"c0000","status":"accepted","by":"hugo"}]'
ival datasets freeze soporte-acme --split 60/40 --seed 7
ival datasets coverage soporte-acme
ival datasets import-logs soporte-acme logs.jsonl
ival datasets register datasets/golden/v2.jsonl --id golden \
  --corpus datasets/golden/documents
ival experiments run --system my-rag --dataset golden --top-k 10 --mode hybrid \
  --gold-overlap 0.6 \
  --comparison-mode fixed_retrieval --retrieval-system reference-rag \
  --models-json '{"llm":{"provider":"openai-compatible","model":"gpt-x",
                         "base_url":"https://llm.example/v1",
                         "prompt_template":"Question: {{QUESTION}}\\nEvidence: {{EVIDENCE}}",
                         "max_tokens":400,"retries":2},
                  "judge":{"provider":"openai-compatible","model":"qwen-judge",
                           "base_url":"http://localhost:11434/v1"}}'
ival judge run <experiment_id> --project soporte-acme
ival judge get <experiment_id>
ival judge calibrate <experiment_id> --project soporte-acme --labels human.jsonl
ival feedback <experiment_id>
ival diagnose <experiment_id>
ival compare <baseline_id> <candidate_id>
ival scorecard <experiment_id>
ival scorecard <experiment_id> --project soporte-acme
ival leaderboard --project soporte-acme
ival decide --experiments <id1>,<id2> --project soporte-acme
ival experiments get <experiment_id>
ival experiments list
```

`llm.prompt_template` is used by local OpenAI-compatible systems and must
contain `{{QUESTION}}` and `{{EVIDENCE}}`. Local model specs provide the
provider URL, model, environment-referenced key, temperature, token limit,
retry count and token prices; these values are applied to the actual request.

stdout contains one JSON object per command; errors go to stderr as:

```json
{"code":"not_found","message":"...","suggestion":"...","status_code":404}
```

Exit codes: `0` success, `2` validation, `3` runtime, `4` not found.

## HTTP API

`GET /v1/manifest` returns the capability document (endpoints, workflow, error
codes and exit codes). Example full loop:

```bash
curl -X POST localhost:8000/v1/systems -H 'Content-Type: application/json' -d '{
  "id":"local-ref","name":"Reference","kind":"local",
  "config":{"source_dir":"datasets/golden/documents","storage_backend":"memory"}}'

curl -X POST localhost:8000/v1/datasets -H 'Content-Type: application/json' -d '{
  "path":"datasets/golden/queries.jsonl","id":"gold",
  "corpus":"datasets/golden/documents"}'

curl -X POST localhost:8000/v1/experiments -H 'Content-Type: application/json' -d '{
  "system_id":"local-ref","dataset_id":"gold","top_k":10,
  "gold_span_overlap":0.6,"retrieval_mode":"hybrid"}'
```

Response:

```json
{
  "experiment_id": "...",
  "status": "completed",
  "metrics": {"recall_at_k": 0.8, "mrr": 0.69, "latency_p95_ms": 1.5},
  "artifacts": {"result": "...", "trace": "...", "feedback": "..."},
  "feedback": {"findings": [{"code": "...", "severity": "...", "recommended_actions": []}]}
}
```

## Connecting an external RAG system

Register `kind: "http"` with these endpoints:

### `POST retrieve_url`

Request:

```json
{"query":"...","top_k":10,"filters":{}}
```

Response:

```json
{"results":[{"chunk_id":"c1","text":"...","score":0.9,
             "document_id":"d1","source_uri":"file:///a.md","metadata":{}}]}
```

### `POST generate_url`

Request:

```json
{"query":"...","evidence":[{"chunk_id":"c1","text":"...","document_id":"d1","score":0.9}],
 "models":{"llm":{"provider":"openai-compatible","model":"gpt-x","base_url":"https://llm.example/v1"}}}
```

Response:

```json
{"text":"... [c1]","citations":["c1"],"confidence":0.8,"abstained":false,
 "usage":{"prompt_tokens":100,"completion_tokens":20,"cost_usd":0.001}}
```

When a remote `SystemSpec` is evaluated with non-default `models.llm`,
`models.embedding` or `models.reranker`, register it with the
`model_override` capability. Ival sends a `models` object to retrieve and
generate requests and rejects non-default candidates if the capability is
missing. The endpoint must apply these overrides for the experiment to represent
the requested candidate; otherwise compare separate registered system endpoints.

Credentials are referenced by `api_key_env` (the name of an environment
variable), never embedded in the registry. The adapter retries transient HTTP
errors and records failures per case in the experiment trace.

## Dataset format

JSONL, one case per line:

```json
{"id":"q01","query":"...","relevant_chunk_ids":["c1"],
 "relevant_document_ids":[],"relevant_sources":[],"relevant_keywords":["1000 EUR"],
 "expected_facts":["1000 EUR"],"intent":"coverage","answerable":true,
 "metadata_filters":{}}
```

At least one relevance signal is required. Explicit `relevant_chunk_ids` give
the most precise citation scoring; keyword/source signals work when chunk IDs
are not stable across systems.

Case format **v2** extends the above with `type`, `turns`, `gold_spans`,
`reference_answer`, `required_facts`, `forbidden_claims`, `expected_behavior`,
`language`, `difficulty`, `origin` and `review`. A gold span has
`document_id`, `start`, `end` and an optional literal `text`. When `text` is
present it is used directly; otherwise the offsets are read from the corpus
passed with `--corpus` at registration (or `corpus` in `POST /v1/datasets`).
Text is normalised (accents, thousands separators, `€`/`EUR`) and a chunk is
relevant when it contains or overlaps a gold excerpt by at least
`gold_span_overlap` (default `0.6`). That makes recall comparable between
systems with different chunk IDs. Each case records `relevance_method`
(`gold_spans`, `legacy_v1` or `legacy_fallback`) in the result and in a
`relevance` trace event; cases without usable spans fall back to the v1
keyword/source signals. v1 cases keep loading; use `ival datasets migrate` to
convert them. A project workspace created with
`ival projects init` contains `project.yaml`, `corpus/manifest.json` with hashes,
`datasets/v1/{dev,test}.jsonl`, `rubric/v1.yaml` and directories for systems,
runs and reports. `projects/` is gitignored because corpora may hold client data.

## Fair comparison

`comparison_mode` is part of the experiment identity and is recorded in the
`generate` trace event together with `prompt_hash`, `max_tokens` and `retries`:

- `end_to_end`: each system retrieves and generates with its own stack.
- `fixed_retrieval`: evidence is cached per dataset and retrieval configuration;
  every candidate receives chunks from the explicit `retrieval_system_id`.
- `gold_context`: generation receives only the gold excerpts; it measures the
  ceiling of the LLM. The dataset needs `gold_spans.text` or a registered corpus.

Every `retrieve` and `generate` event carries an `evidence_fingerprint`, so an
agent can verify that two candidates saw byte-identical evidence.

## Dataset workflow

Candidates are generated by stratified passage sampling (all types and
documents), validated against the corpus (offsets, supported reference answer,
no question that copies the passage, near-duplicates and truly unanswerable
cases) and queued for review with status `pending | accepted | edited |
rejected`. `ival datasets review` with no decisions returns the pending queue
as JSON; with `--decisions-json` it records the human decision. `freeze`
requires no pending cases, writes a stratified 60/40 `dev`/`test` split with a
fixed seed, hashes both files and refuses to rewrite a frozen dataset.
`import-logs` masks common email, phone, card, IBAN, DNI/NIE and UUID patterns.
This is not full anonymization: review imported questions for names and other
personal data before sending them to any external model.

## Rubric and decision

`ival scorecard` produces a 0–100 score from the rubric weights and evaluates
the gates (`forbidden_claims_rate`, `unsafe_compliance_rate`, `faithfulness`,
`latency_p95_ms`, cost per 1k conversations). A failed gate disqualifies the
candidate. `ival leaderboard` ranks experiments and marks the Pareto frontier
of score, cost and p95 latency. `ival decide` emits `reports/decision.json`
with the winner or a tie, the score differences, the hashes of the artifacts
used and a textual reason. No timestamps or absolute paths are included, so
recalculating the same artifacts produces the file byte for byte. `confidence_intervals`
is populated with 95% paired bootstrap confidence intervals when paired comparisons
or metric CIs are computed.

## LLM judge

The judge is configured under `models.judge` at experiment creation, so its
provider, model, declared `family`, prompt and hash are part of the
`experiment_id`. Supported executors:

- `openai-compatible`: OpenAI Chat Completions-compatible endpoints, including
  Ollama, vLLM and OpenRouter. Set `base_url`, `model` and optionally
  `api_key_env`; the secret is read from the environment, never stored.
- `claude-cli`: runs `claude -p` with the signed-in CLI subscription. It removes
  `ANTHROPIC_API_KEY` from the child environment and never uses the API key.

Then run `ival judge run <experiment_id>`. Each answer is judged alone on four
0/1/2 dimensions: correctness against the reference, faithfulness to retrieved
evidence, usefulness and tone. The judge must provide an exact passage quote
for every dimension; quotes that do not match retrieved evidence are rejected.
Verdicts are cached by case, answer, passages, judge and prompt hashes, so
rejudging the same artifacts does not call the model again. The report warns
when the judge and candidate share a model family. Different judges can be
configured for different candidate experiments. Experiment artifacts retain
retrieved passage text for later judgment; the default `.rageval/` store is
gitignored. Protect any custom `RAGEVAL_HOME` with the same care as the corpus.

Before judge metrics can affect a score, calibrate against **30 distinct
human-labeled cases** with `ival judge calibrate`. The JSONL labels contain one
case and four integer ratings per line:

```json
{"case_id":"q01","correctness":2,"faithfulness":2,"usefulness":1,"tone":2}
```

Calibration reports Cohen's kappa per dimension and its macro-average. If any
dimension falls below 0.6, judge metrics are marked `unreliable`;
judge-weighted rubric terms are excluded from the score unless all dimensions
are reliable. Pass `--project` to
calibration, `scorecard`, `leaderboard` and `decide` to apply that project's
calibration.

The HTTP API exposes `POST /v1/judge/{experiment_id}` with
`{"project_id":"soporte-acme"}` and `GET /v1/experiments/{experiment_id}/judge`
for the stored verdicts. Use the CLI for calibration so the API does not need
access to an arbitrary local labels file.

## Rerankers

`--reranker` accepts `none`, `lexical`, `cohere`, `cross_encoder` (local
`sentence-transformers`, optional dependency) and `http` (generic endpoint
returning Cohere-style `results` or a parallel `scores` array). Model name,
base URL and `api_key_env` are supplied under `reranker` in `--models-json`;
credentials are always read from the environment.

## Answer scoring

Answer metrics are deterministic: text is normalised before comparison
(accents, thousands separators, `€`/`EUR`, units and dates), and typed facts
(`amount`, `date`, `duration`, `text`) have their own comparators. Each case
reports `required_facts_recall`, `forbidden_claims_rate` (must be `0.0`),
`citation_correctness`, `citation_format_rate`, `behavior_accuracy`,
`language`, `answer_length`, p50/p95 latency and token/cost totals per layer.
Faithfulness checks the full cited passage. A malformed citation is a
`citation_issues` entry on a non-abstained answer, so a formatting defect is
not silently converted into an abstention.

## Feedback contract

Findings use stable codes such as `low_recall`, `poor_ranking`,
`low_faithfulness`, `abstention_mismatch`, `citation_mismatch`, `high_latency`,
`high_cost`, `weak_intent` and `execution_errors`. Each finding includes:

- `metric_values`: exact numbers that triggered the rule;
- `case_ids`: affected cases for reproduction;
- `recommended_actions`: `config_path`, `suggested_value`, `expected_effect`.

An agent can apply a recommendation, re-run the experiment with the same
dataset id, and call `compare` to verify the change.


## Candidate matrix sweep (`ival sweep`)

Run a single command to benchmark embeddings (including Matryoshka `dimensions`),
rerankers (with pre/post-rerank nDCG gain), and LLMs (including `reasoning_effort` /
`effort` and `temperature: null` for reasoning models), with automatic resume via
`experiment_id`, budget cap, and quality/cost/latency Pareto ranking:

```yaml
system_id: my-rag
project_id: soporte-acme
split: dev
comparison_mode: end_to_end
models:
  judges:
    - provider: openai-compatible
      model: openai/o3-mini
      base_url: https://openrouter.ai/api/v1
      api_key_env: OPENROUTER_API_KEY
      parameters: { temperature: null, effort: high }
    - provider: claude-cli
      model: sonnet
      parameters: { effort: high }
embeddings:
  - provider: openai-compatible
    model: text-embedding-3-large
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    parameters: { dimensions: 256 }
  - provider: openai-compatible
    model: text-embedding-3-large
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    parameters: { dimensions: 1536 }
rerankers:
  - { provider: none, model: none }
  - { provider: lexical, model: lexical-v1 }
llms:
  - provider: openai-compatible
    model: openai/gpt-4o-mini
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
  - provider: openai-compatible
    model: openai/o3-mini
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY
    parameters: { temperature: null, effort: medium }
```

```bash
ival sweep --matrix candidates.yaml --dry-run
ival sweep --matrix candidates.yaml --max-cost-usd 10 --run-judge
```

## LLM dataset synthesis & full review

Pass `--generator <profile_id>` or `--generator-json` to `ival datasets synthesize`
to generate realistic questions, reference answers, `gold_spans` offsets, and
typed `required_facts` with an LLM (respecting `--dry-run` and `--max-cost-usd`).
`ival datasets review` accepts edits to `query`, `reference_answer`, `gold_spans`,
`required_facts`, `forbidden_claims`, `expected_behavior`, `difficulty`, and
`answerable`.

## Model profiles (`ival models`)

Register reusable model profiles globally (`$RAGEVAL_HOME/models/*.yaml`) or per
project (`projects/<id>/models.yaml`, which overrides global profiles with the
same id). Every profile has an `id`, a `role` (`embedding | reranker | llm | judge`),
and a `ModelSpec` (optionally built from a provider `preset` such as `openai`,
`openrouter`, `ollama`, `cohere`, `claude-cli`, `local-hashing`, `local-extractive`,
`local-lexical`, or `sentence-transformers`).

```bash
ival models register --id text-emb-3-large-1536 --role embedding \
  --preset openai --model text-embedding-3-large --dimensions 1536
ival models register --id text-emb-3-large-256 --extends text-emb-3-large-1536 --dimensions 256
ival models register --from-file models.yaml --project soporte-acme
ival models list --role llm --project soporte-acme
ival models get text-emb-3-large-256
```

Profiles can be referenced by alias or with lightweight overrides anywhere models
are configured (`experiments run --models-json`, `datasets synthesize --generator`,
`sweep --matrix`, and `POST /v1/experiments`):

```bash
ival experiments run --system my-rag --dataset golden --dry-run \
  --models-json '{"llm":{"profile":"o3-mini-medium","effort":"high"},"embedding":"text-emb-3-large-256"}'
```

Experiment identity (`experiment_id`) and caches are always computed from the
resolved `ModelSpec` hash, never the alias alone. `ival models register` and
`--dry-run` validate `api_key_env` environment variables, embedding `dimensions`,
and LLM/judge `effort` / `reasoning_effort` before executing calls. HTTP endpoints:
`GET /v1/models`, `POST /v1/models`, and `GET /v1/models/{id}`.

## Interactive terminal UI (`ival tui`)

For human inspection from a terminal, `ival tui` launches a zero-dependency
`curses` interface with tabs for Overview, Experiments, Leaderboard, Models,
Systems/Datasets, and Projects (`1`–`6`, `j`/`k` to navigate, `Enter`/`d` for
experiment detail, `m` + `c` to compare two experiments, `q` to quit). Pass
`--print` (or pipe stdout in a non-TTY shell) to print a formatted table
snapshot directly:

```bash
ival tui
ival tui --view leaderboard --project soporte-acme --print
ival tui --view detail --experiment <experiment_id> --print
ival tui --view compare --baseline <id1> --candidate <id2> --print
```
