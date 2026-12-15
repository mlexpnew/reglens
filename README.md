# RegLens

![CI](https://github.com/mlexpnew/reglens/actions/workflows/ci.yml/badge.svg?branch=main)

**SEBI compliance assistant for Research Analysts and Investment Advisers: alerts for every new circular that applies to you, and answers with the exact page to cite.**

> Status: **v2.0, product.** Automatic SEBI coverage, email alerts, web app with accounts and Razorpay billing, trust signals on every answer, DPDP-ready data controls. Multi-agent RAG, deterministic eval on 36 labeled questions, Docker image smoke-tested in CI.

![RegLens web app answering a question with a page-level citation and an amendment warning](docs/screenshots/app-demo-data.png)
_Web app with demo data: each claim links to its page, and a cited circular that a newer one amended is flagged._

### Results at a glance ([latest eval run](https://github.com/mlexpnew/reglens/actions/runs/48776128886))
| | Score |
|---|---|
| Fully correct answers (answerable questions) | **100%** (was 87% before date-aware retrieval) |
| Citation precision / recall | **98% / 100%** |
| Refusal accuracy on unanswerable + off-topic questions | **100%** (0 hallucinated answers) |
| Claims with a number not found in the cited page | **0%** |
| Correct circular ranked first by retrieval | 95% (98% in top 4) |
| Latency p50 / p95 | 6.3 s / 16.9 s |

## Product
| Feature | What it does |
|---|---|
| **Automatic coverage** | Checks SEBI's RSS feed and its circulars, master circulars and regulations listings every day; new documents are downloaded and indexed with no manual step. A live run found 88 documents, including the RA and IA master circulars |
| **Alerts** | Each new circular is tagged by who it is addressed to ("To, All registered Research Analysts"). Subscribers to that licence get one email with a summary, the actions and the deadline, each linked to its page. Actions whose numbers are not on the cited page are dropped |
| **Web app** | Sign up, pick your licences, ask in plain English, browse circulars for your licence with their dates and actions, keep an audit log of every answer |
| **Trust signals** | Every answer shows how current the index is, links each claim to the exact PDF page, and warns when a cited circular has been amended or superseded by a newer one |
| **Privacy** | PAN, Aadhaar, phone, email and account numbers are masked before the question reaches any LLM, the logs or the audit log. Data export and account erasure in Settings; consent at sign-up |
| **Plans and billing** | Free: 20 answers a month. Pro (₹1,999 a month, set by env): 500 answers and CSV audit export. Razorpay orders, signature-checked checkout, verified webhooks, applied exactly once |

## Demo

![RegLens answering a multi-part SEBI question with verified citations, then refusing an off-topic question](docs/demo.gif)

_Real run, not sped up: about 20 s of model loading, then a verified answer in 16 s; the off-topic question is refused in about 1 s with no LLM call._

**Try the agent in 1 minute, no install:** Actions > Ask > Run workflow, type a question, read the cited answer in the job log ([example run](https://github.com/mlexpnew/reglens/actions/runs/40467064514)).

**Record a terminal demo** (a real run, needs `GEMINI_API_KEY` and `make ingest` first):

```bash
brew install vhs        # or: go install github.com/charmbracelet/vhs@latest
vhs docs/demo.tape      # writes docs/demo.gif
```

## Why
Compliance teams cannot trust an answer they cannot trace. RegLens refuses to answer without a citation, and every release is gated on measured faithfulness.

## Architecture
```
question -> Planner -> Retriever (ChromaDB) -> Analyst -> Compliance Checker -> cited answer
                                                   ^              |
                                                   +-- revise ----+ (max 1 loop, else "insufficient evidence")
```
Served by FastAPI with API key auth, rate limiting, PII-masked JSON logs and `/metrics`.

## Ingestion
| Step | Design choice |
|---|---|
| Sources | `data/sources.csv` manifest of 12 real SEBI circulars; every chunk carries title, date, URL |
| Download | Idempotent, atomic writes, verifies `%PDF` header, polite rate limit |
| Parse | Strips repeated letterheads and page numbers; flags scanned PDFs instead of indexing noise |
| Chunk | Paragraph-aware, 1000 chars, 150 overlap, page range kept for citations |
| Store | ChromaDB (cosine), deterministic chunk IDs so re-runs upsert, never duplicate |

### Verified run ([Ingest #1](https://github.com/mlexpnew/reglens/actions/runs/40330415529))
| Documents | Pages | Chunks | Failed docs | Time |
|---|---|---|---|---|
| 12 | 46 | 82 | 0 | 8.6 s |

Retrieval smoke test: *"What is the Credit Risk-o-Meter for debt securities?"* returned the correct circular for all top 3 results (cosine similarity 0.70 to 0.73).

Re-run anytime: **Actions > Ingest > Run workflow**.

## Retrieval and agents
```
question -> retrieve (bge-small, top 12) -> rerank (bge-reranker, top 4) -> relevance gate
                                                                          |-- below 0.10 -> refuse
                                                                          '-- pass -> Analyst (Gemini) -> citation check -> answer
```
| Piece | Design choice |
|---|---|
| Embeddings | Hugging Face `BAAI/bge-small-en-v1.5`; one Chroma collection per model so vectors never mix |
| Reranker | Hugging Face `BAAI/bge-reranker-base` cross-encoder, then a relevance gate *before* any LLM call |
| Orchestration | LangGraph: `retrieve -> rerank -> (refuse \| analyze)` |
| Analyst | Gemini at temperature 0, JSON output; every claim must cite a source label |
| Citation check | Done in code, not trusted to the model: claims citing unknown sources are dropped; no valid claim means refusal |
| Resilience | Exponential backoff with jitter for Gemini 429/5xx and for flaky PDF downloads |

### Verified demo ([Ask #6](https://github.com/mlexpnew/reglens/actions/runs/40463751205))
| Question | Result | Cited source | Top rerank relevance | Latency |
|---|---|---|---|---|
| What is the Credit Risk-o-Meter and which securities does it apply to? | Answered | Credit Risk-o-Meter circular, 07 Oct 2026, pp. 1-7 | 0.97 | 10.4 s |
| What are the revised position limits for clients in commodity derivatives? | Answered | Commodity position limits circular, 09 Sep 2026, p. 4 | 0.85 | 5.7 s |
| What must stock brokers display on their trading apps under Project Jagrook? | Answered | Project Jagrook circular, 01 Oct 2026, pp. 1-2 | 1.00 | 12.5 s |
| Who won the 2011 Cricket World Cup? (off-topic) | **Refused** | none | below 0.10 | 6.0 s |

All 3 in-scope answers cited the correct circular; the off-topic question was refused without calling the LLM.
Ask your own question: **Actions > Ask > Run workflow**.

## Planner and Compliance Checker
```
retrieve -> gate --(nothing relevant)--> refuse                         (0 LLM calls)
              \-> plan --(sub-queries)--> expand -> analyze -> check --(verified)--> answer
                     \--------------------------------^    ^        |
                                                          \-revise-/  (max 1)
```
| Piece | Design choice |
|---|---|
| Gate first | Planner runs only after the relevance gate passes, so off-topic questions stay free |
| Planner | Splits multi-part questions into at most 3 sub-queries; each is reranked against itself so every part gets its own evidence |
| Checker, layer 1 | Code: every number in a claim must appear in its cited source. Catches invented figures even if the reviewer model says "supported" |
| Checker, layer 2 | LLM reviewer judges each claim against only the sources it cites |
| Fail closed | Missing verdict or unreadable reviewer output counts as unsupported |
| Revise loop | Rejected claims go back to the Analyst once with reasons; still unsupported claims are removed; nothing verified means refusal |
| Ablation | `REGLENS_USE_PLANNER` / `REGLENS_USE_CHECKER` switch agents off, so evaluation can measure what each adds |

### Verified demo ([Ask #7](https://github.com/mlexpnew/reglens/actions/runs/40467064514))
| Question | Result | Sub-queries | Sources cited | Latency |
|---|---|---|---|---|
| What is the Credit Risk-o-Meter and which securities does it apply to? | Verified | 2 | Credit Risk-o-Meter circular | 22.3 s |
| What are the revised position limits for clients in commodity derivatives? | Verified | 0 | Position limits circular, p. 4 | 11.7 s |
| What must stock brokers display on their trading apps under Project Jagrook? | Verified | 0 | Project Jagrook circular | 22.6 s |
| What is the Credit Risk-o-Meter, **and** what are the position limits for broad commodities? | Verified, both parts answered | 2 | Credit Risk-o-Meter **and** Position limits circulars | 22.0 s |
| Who won the 2011 Cricket World Cup? (off-topic) | **Refused**, 0 LLM calls | 0 | none | 6.7 s |

Trade-off measured: the Checker adds an LLM call, so verified answers take roughly 2x longer than without it (12 to 23 s vs 6 to 12 s). The evaluation below measures whether the accuracy gain is worth it.

## Evaluation

`python -m reglens.eval` scores RegLens on 36 labeled questions (27 single, 3 multi part, 4 unanswerable, 2 off topic). Scoring is deterministic: fact matching against expected values, cited circulars against gold circulars, numbers checked against cited pages. No LLM judge, so scores are reproducible and free to compute.

### Retrieval (no LLM, [final run](https://github.com/mlexpnew/reglens/actions/runs/48742330199))
| Metric | Score |
|---|---|
| Correct circular ranked first (recall@1) | 95% |
| Correct circular in top 4 (recall@4) | 100% |
| Answerable questions passing the relevance gate | 97% |
| Off topic / unanswerable blocked by the gate alone | 50% |

The gate is a cheap first filter, not the last line: the Analyst and Checker refused 100% of the negatives that slipped past it.

### Answer quality: why the first numbers were discarded
Eval #3 hit Gemini's **free tier daily quota** after 9 questions; 27 of 36 rows were `429 RESOURCE_EXHAUSTED`, not wrong answers. Publishing that as "60% accuracy" would have been misleading, so the harness was hardened instead:

| Fix | What it does |
|---|---|
| Provider chain | `REGLENS_LLM="groq:openai/gpt-oss-120b,gemini:gemini-2.5-flash"`: Groq first, Gemini as fallback; Ollama and OpenRouter also supported. Providers without a key are skipped |
| Quota aware | A daily quota 429 is detected and never retried; remaining questions are marked **skipped**, not wrong |
| Checkpoint + resume | Every row is saved as it finishes; `--resume` (or the workflow's *resume* box) runs only what is missing |
| Coverage gate | The report shows `completed / total` per config, and the run **fails** below 90% coverage, so partial runs can never pass as results |

### v1.0 baseline run ([Eval, 11 Dec 2026](https://github.com/mlexpnew/reglens/actions/runs/48742330199))
36/36 questions completed per config, 0 errors, 0 quota skips. LLM: `gemini-2.5-flash`. Full per-question table: [docs/eval/report-2026-12-11.md](docs/eval/report-2026-12-11.md).

| Metric | full (Planner + Checker) | no_checker |
|---|---|---|
| Fully correct answers (answerable) | 87% | 90% |
| Fact recall | 87% | 90% |
| Citation precision | 100% | 100% |
| Citation recall | 100% | 100% |
| Refusal accuracy (unanswerable + off-topic) | 100% | 100% |
| Claims with ungrounded numbers | 0% | 0% |
| Latency p50 / p95 (s) | 5.5 / 15.3 | 5.0 / 12.4 |
| LLM calls per question | 2.7 | 1.8 |
| Approx. tokens per question | 1,716 | 1,071 |

**What the ablation says (reported as measured, not as hoped):**
- **The system never answered wrongly.** In both configs every miss was a *refusal*, never a wrong or uncited answer. For compliance, that is the failure mode you want.
- **The Checker did not raise accuracy on this set.** The code-level citation check in the Analyst already kept ungrounded claims at 0%, so the Checker found nothing to fix and cost +0.9 LLM calls, +60% tokens and one extra over-cautious refusal (`angel-2`). It stays on by default as defence in depth for weaker models and harder questions, and can be switched off with `REGLENS_USE_CHECKER=0` where cost matters more.
- **Main failure mode was effective dates** (`epi-2`, `ra-3`, `cas-2`): the sentence sits in a closing paragraph next to boilerplate and ranked low.

### Fix: date-aware retrieval ([Eval, same LLM](https://github.com/mlexpnew/reglens/actions/runs/48776128886))
Each document now gets an extra **key dates** chunk at ingest: every sentence that says when something takes effect or is due ("shall come into force", "with effect from", "within 30 days", "until September 03, 2026"), with its page. No LLM involved.

| Metric (`gemini-2.5-flash`, full config) | Before | After |
|---|---|---|
| Fully correct answers | 87% | **100%** |
| Effective-date questions answered | 0 of 3 | **3 of 3** |
| Citation precision | 100% | 98% (one answer also cited the RA master circular it amends) |
| Ungrounded numbers / refusal accuracy | 0% / 100% | 0% / 100% |

Same model before and after. Three of the four recovered questions are the date questions the fix targets; the fourth (`angel-2`) was an over-cautious refusal and is most likely run-to-run variation, so read 100% as one run, not a guarantee. On Groq `gpt-oss-120b` the same build scores 97% (`angel-2` refused again). Full table: [docs/eval/report-2026-12-11-date-fix.md](docs/eval/report-2026-12-11-date-fix.md).

## Production API
```
client --X-API-Key--> FastAPI /v1/ask --> auth --> rate limit --> concurrency slot --> agent graph
                         |                                                              |
                         +--> JSON logs (PII masked) <-------- outcome, latency --------+
                         +--> /metrics (Prometheus)   /healthz (liveness)   /readyz (index + graph)
```
| Concern | Design choice |
|---|---|
| Auth | `X-API-Key` checked in constant time against `REGLENS_API_KEYS`; **fails closed** when no key is configured |
| Rate limit | Token bucket per key (`REGLENS_RATE_LIMIT`/min), `429` with `Retry-After`; rejected before any model or LLM work |
| Back-pressure | Bounded concurrency (`REGLENS_MAX_CONCURRENCY`), `503` + `Retry-After` when saturated |
| Failure mapping | Refusal is a normal `200` with `refused: true`; all LLM providers out of quota is `503`; internal errors are `500` with a request id, never a stack trace |
| PII-masked logs | One JSON line per request; PAN, Aadhaar, Indian mobile, email and account numbers are masked **in the formatter**, so no handler ever sees them. Keys are logged only as an 8-char SHA-256 id |
| Observability | `/metrics`: requests by route and status, answers by outcome (verified / refused / error), latency histogram, rejections by reason. No question text in metrics |
| Readiness | `/readyz` returns `503` with the reason (empty index, no LLM key) instead of crashing, so orchestrators route around it |
| Container | CPU-only torch, models baked into the image (no network on cold start), non-root user, healthcheck, index built once into a volume |

```bash
cp .env.example .env          # set REGLENS_SECRET_KEY, GROQ_API_KEY, and optionally SMTP_* and RAZORPAY_*
docker compose up --build     # first start indexes the seed documents, then refreshes every 6 h
open http://localhost:8000    # web app; JSON API at /v1/ask, docs at /docs
```
```json
{
  "request_id": "9f2c1a7e4b0d3e11",
  "answer": "The Credit Risk-o-Meter is an additional disclosure ... [S1]",
  "refused": false,
  "verified": true,
  "sources": [{"label": "S1", "citation": "Introduction of Credit Risk-o-Meter ... (2026-10-07), pp.1-7", "url": "https://www.sebi.gov.in/..."}],
  "sub_queries": ["..."],
  "latency_s": 11.8
}
```
Interactive docs at `localhost:8000/docs`. The **Docker** workflow builds the image on every change and smoke-tests it end to end: 401 without a key, an off-topic refusal, a cited in-scope answer, and the metrics endpoint.

## Deploy on Render
`render.yaml` describes the whole service: Docker, Standard plan (1 CPU, 2 GB RAM), Singapore region, a 5 GB persistent disk at `/data`, health check on `/healthz`, and a generated session secret.

1. Render Dashboard > **New** > **Blueprint**, connect GitHub and pick `mlexpnew/reglens`.
2. Fill in the secrets it asks for: `GROQ_API_KEY` (or `GEMINI_API_KEY`), `SMTP_PASSWORD`, `RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`, `REGLENS_CONTACT_EMAIL`. Leave the others empty for now.
3. **Apply**. The site is up as soon as the build finishes; the seed circulars are indexed in the background within minutes, then the full SEBI discovery runs. Until the first documents are in, questions return "the SEBI index is still being built".
4. After the first deploy, add the Razorpay webhook `https://<your-app>.onrender.com/webhooks/razorpay` (events `payment.captured`, `order.paid`) and put its secret in `RAZORPAY_WEBHOOK_SECRET`.

The Docker workflow runs the same start-up as Render (root-owned disk, background first index) on every change.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate
make install-full        # dev + Hugging Face models + agents (pulls PyTorch, ~1 GB)
make test
make ingest   # downloads circulars, builds the index, runs a sample query
export GROQ_API_KEY=...     # free key from console.groq.com (first in the provider chain)
export GEMINI_API_KEY=...   # optional fallback, free key from aistudio.google.com
reglens-ask "What is the Credit Risk-o-Meter?"
make eval                   # add --resume to continue a run cut short by quota
reglens-refresh             # discover new SEBI documents and index them
export REGLENS_SECRET_KEY=dev && make serve   # web app and API on :8000
```

## Project layout
```
src/reglens/ingest/   manifest, download, parse, chunk, store, pipeline, cli
src/reglens/agents/   LangGraph graph, Planner, Analyst, Checker, LLM providers + fallback
src/reglens/retrieve.py  vector retrieval + cross-encoder reranking
src/reglens/ask.py    question CLI
src/reglens/api/      FastAPI service: auth, rate limit, PII-masked JSON logs, metrics
src/reglens/web/      web app: accounts, plans, Razorpay billing, templates
src/reglens/ingest/discover.py  SEBI RSS + listings discovery
src/reglens/ingest/facts.py     key dates, addressees, supersedes/amends links (no LLM)
src/reglens/refresh.py  discover -> download -> ingest -> record; reglens-refresh
src/reglens/alerts.py   cited circular summaries and email digests
src/reglens/trust.py    as-of date and amended/superseded warnings on every answer
src/reglens/db.py       SQLite: documents, users, audit log, alerts, payments
Dockerfile, docker-compose.yml   container with baked models and a persistent index volume
tests/                unit + end-to-end tests with fakes (no network, no API key)
data/sources.csv      source manifest
```

## Limitations and next steps
- Discovery covers the newest page of each SEBI listing plus the RSS feed; older archives are backfilled with `reglens-discover --listing URL`.
- Retrieval does not yet filter by licence or date; with thousands of documents that becomes the next accuracy lever.
- The privacy policy and terms are a starting template; have a lawyer review them before charging customers.
- Rate limiting and the SQLite database are per process; several replicas need Redis and Postgres.
- Scanned PDFs without a text layer are skipped (OCR planned).
- Not legal advice.
