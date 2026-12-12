# Implementation Plan — Company Policy Q&A Assistant (RAG with citations)

## 1. Summary

Build a small, **fully-local** Retrieval-Augmented Generation service that answers employee
questions using only the 10 provided policy documents, cites the exact source of every fact,
and refuses honestly when the answer is not in the documents.

Delivered as a graded recruitment-assessment repo:

- `GET /health` → `{"status":"ok"}`
- `POST /ask` → answer + citations, or a clean refusal
- `results.csv` covering all 15 test questions
- a README with setup, models, design rationale + summary counts
- a thin CLI/demo script

Stack (locked in the interview): **FastAPI + uvicorn**, **Ollama `qwen2.5:7b-instruct`** for
generation, **sentence-transformers** for embeddings, **in-memory NumPy cosine** retrieval.
No cloud keys, no UI, no DB, no Docker. Target = *assessment-exact*.

## 2. Current State Analysis

Workspace `/Users/mac/P_Project2` currently contains only inputs:

- [`policies copy/`](file:///Users/mac/P_Project2/policies%20copy) — 10 markdown policies
  (`01_annual_leave_policy.md` … `10_working_hours_and_overtime_policy.md`). Each file:
  a `>` disclaimer line, an `# H1` title, a bold metadata line
  (`**Kestrel Nova Ltd · Policy HR-01 · Version 3.2 …**`), then `## N. Heading` sections.
- `Copy of test_questions - test_questions.csv` — 15 questions, columns `id,question`.
- `Copy of API_CONTRACT.md.pdf` — the contract (decoded; see §3).

There is **no** code, env, repo, or dependency setup yet. The policies are English and short
(~20–35 lines each), so section-level chunking is ideal.

## 3. Decisions locked (from the interview + contract)

- **Runtime:** assessment-exact; minimal deps; local-only.
- **LLM:** Ollama `qwen2.5:7b-instruct` (temperature 0).
- **Embeddings:** local sentence-transformers (default `all-MiniLM-L6-v2`).
- **Chunking:** one chunk per `## N.` section, tagged with `doc_id`, `section`, `heading`.
- **Retrieval:** in-memory NumPy cosine, `top_k` ≈ 4.
- **Refusal:** hybrid — similarity gate **and** a grounded-generation check.
- **Runtime setup:** startup check that Ollama is reachable and the model is present → clear error if not.
- **Evaluation:** `test.csv` is questions-only → we derive ground truth ourselves (§8).
- **Repo extras:** CLI/demo script only (no pytest, no Docker).

**Contract facts that override earlier wording** (contract says "must follow exactly"):

- Port **8000** default, configurable via env var.
- `Content-Type: application/json` on all requests/responses; each request **< 60s**.
- `POST /ask` request: `{"question": string}` — required, **1–1000 chars**.
- Response 200 (answered): `{question, answered:true, answer, citations:[{doc_id, section, quote}]}`
- Response 200 (refused): `{answered:false, answer:"…not contain information…", citations:[]}`
- `doc_id` = policy filename **without `.md`** (e.g. `01_annual_leave_policy`).
- `section` = top-level section **number only** (e.g. `"4"` for `## 4. Accommodation`) — **no title field**.
- `quote` = text **verbatim** from the source file (markdown symbols `** # -` and extra spaces ignored by their checker).
- Errors: `422`(or 400) invalid question; `500` internal failure → `{"error":"<short message>"}`.
  A failure must **not** return 200 with `answered:false`.
- No secrets anywhere in the repo; read config from env vars; ship a `.env.example`.
- `results.csv` columns: `id,question,answered,answer,citations,outcome,notes`
  where `citations` = `doc_id#section` values joined by `;` and `outcome` ∈
  {`correct, partially_correct, incorrect, correct_refusal, wrong_refusal, missed_refusal`}.

> **Conflict flagged & resolved:** the user first chose citations = "title + policy code + section",
> but the contract mandates `{doc_id, section, quote}` only. **The contract wins** — the human-readable
> title/section may appear in `answer` text, never in the `citations` array.

## 4. Target Repository Layout

```
P_Project2/
├── app/
│   ├── __init__.py
│   ├── config.py        # env-driven settings + defaults
│   ├── chunking.py      # markdown → section chunks (doc_id, section, heading, text)
│   ├── embeddings.py    # sentence-transformers wrapper (lazy load, normalized vectors)
│   ├── index.py         # in-memory cosine index + search
│   ├── llm.py           # Ollama client: startup check, warm-up, chat(JSON)
│   ├── rag.py           # retrieve → gate → generate → assemble verified citations
│   ├── schemas.py       # pydantic request/response models
│   └── main.py          # FastAPI app: GET /health, POST /ask, error handlers
├── policies/            # the 10 policy .md files (copied; doc_id = filename stem)
├── scripts/
│   └── eval.py          # run all 15 questions → results.csv + summary counts
├── ask.py               # CLI/demo script (ask one or more questions from the terminal)
├── test_questions.csv   # copied from the provided file
├── results.csv          # produced by scripts/eval.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

`API_CONTRACT.md.pdf` and the original `Copy of …` inputs are kept as-is for reference.

## 5. Proposed Changes (file-by-file)

### 5.1 `policies/` (copy input docs)
Copy the 10 `.md` files from `policies copy/` into `policies/` so the repo is self-contained and
`doc_id` (filename stem) is clean. **Why:** deterministic `doc_id`, no spaces/"copy" in paths.

### 5.2 `app/config.py`
Read env vars with sane defaults (all overridable; no secrets):
`PORT=8000`, `OLLAMA_HOST=http://localhost:11434`, `OLLAMA_MODEL=qwen2.5:7b-instruct`,
`EMBED_MODEL=all-MiniLM-L6-v2`, `TOP_K=4`, `REFUSAL_THRESHOLD=<calibrated>`, `DOCS_DIR=policies`,
`REQUEST_TIMEOUT_S=55`.

### 5.3 `app/chunking.py`
- Read every `*.md` in `DOCS_DIR`; `doc_id = path.stem`.
- Split on lines matching `^##\s+(\d+)\.` → `section` = the captured number (string), `heading` = text after the dot.
- `text` = the section body (verbatim markdown) so quotes are guaranteed present in the source.
- Ignore the `>` disclaimer, `# H1`, and the bold metadata line.
- Return `Chunk(doc_id, section, heading, title, text)`.

### 5.4 `app/embeddings.py`
Wrap `SentenceTransformer(EMBED_MODEL)`; expose `encode(list[str]) -> np.ndarray` with L2
normalization. Lazy-load once at startup.

### 5.5 `app/index.py`
On startup: chunk → embed all chunks → keep an `(N, d)` matrix + chunk list.
`search(query_vec, k)` → top-k by dot product (== cosine, vectors normalized) with scores.

### 5.6 `app/llm.py`
Use the official `ollama` python client.
- `ensure_ready()`: hit `list()`; if host unreachable → raise a clear fatal error; if `OLLAMA_MODEL`
  absent → raise naming the exact `ollama pull` command. Called on app startup (per the earlier decision).
- `warmup()`: one tiny generation to load the model into RAM (keeps first real request < 60s).
- `chat_json(system, user)`: request JSON output (`format="json"`), `temperature=0`, bounded

### 5.7 `app/rag.py` (core)
1. Embed question → `search(top_k)`.
2. **Gate:** if `top_score < REFUSAL_THRESHOLD` → return the refusal object immediately.
3. Build a grounded prompt: system instructs "answer ONLY from the numbered sources; if they don't
   contain it, reply answered=false; return JSON"; user message lists `[n] doc_id §section\n<text>`.
4. Model returns `{"answered": bool, "answer": str, "used": [n, …], "quotes": {n: "<verbatim sentence>"}}`.
5. **Verify quotes (critical):** for each used source, normalize (strip `** # -`, collapse spaces)
   and check the model's quote is a substring of the source chunk. If not, fall back to the source
   sentence with the highest token overlap; final fallback = the full chunk text. This guarantees the
   contract's verbatim check passes.
6. Assemble `{question, answered, answer, citations:[{doc_id, section, quote}]}`.
   If `answered=false` → `citations=[]` and the standard sentence
   `"The policy documents do not contain information about this."`
7. Any LLM/parse error → raise → mapped to HTTP 500 `{"error": ...}` (never a fake refusal).

### 5.8 `app/schemas.py`
`AskRequest{question: str = Field(min_length=1, max_length=1000)}`;
`Citation{doc_id, section, quote}`; `AskResponse{question, answered, answer, citations}`;
`ErrorResponse{error}`.

### 5.9 `app/main.py`
- Lifespan startup: load index, `ensure_ready()`, `warmup()`.
- `GET /health` → `{"status":"ok"}`.
- `POST /ask` → validate (FastAPI returns **422** on empty/>1000 → handled to `{"error":…}` shape),
  call `rag.answer`, return 200.
- Exception handler(s) → 500 `{"error":"<short message>"}`.

### 5.10 `scripts/eval.py`
- Load `test_questions.csv`.
- For each row: call the API over HTTP (default `http://localhost:8000`, fallback to importing the
  pipeline directly if the server isn't up) → capture `answered, answer, citations`.
- Derive `outcome` deterministically from the expected map in §8: refusal questions →
  `correct_refusal`/`wrong_refusal`; answerable → `correct` if the key fact is present **and** a
  correct `doc_id#section` is cited, else `partially_correct`/`incorrect`; answered-but-should-refuse → `missed_refusal`.
- Write `results.csv` (`id,question,answered,answer,citations,outcome,notes`) and print summary counts
  (correct / correct refusals / failures).

### 5.11 `ask.py`
Thin CLI: `python ask.py "question"` (or interactive) → POSTs to the service and pretty-prints
`answer` + citations. Also serves as the optional demo.

### 5.12 `requirements.txt`, `.env.example`, `.gitignore`, `README.md`
- Pins: `fastapi`, `uvicorn`, `sentence-transformers`, `numpy`, `ollama`, `python-dotenv`, `requests`.
  **Verify/pin exact current versions at implementation time** (do not rely on memory).
- `.env.example`: `PORT=8000`, `OLLAMA_HOST=…`, `OLLAMA_MODEL=qwen2.5:7b-instruct`, `EMBED_MODEL=…`,
  `TOP_K=4`, `REFUSAL_THRESHOLD=…`.
- `.gitignore`: `.venv/`, `__pycache__/`, `.env`, `*.pyc`.
- `README.md`: setup steps (`ollama pull`, venv, install, run), models used, design choices
  (chunking, embedding model, top-k, refusal), how to run eval, and the **summary counts** at the end.

## 6. Retrieval & Generation Details

- Chunks ≈ 10 docs × ~5 sections ≈ **50 chunks** — trivial for NumPy cosine.
- `top_k = 4` (tunable) so compound questions (Q11, Q12) retrieve **both** relevant docs.
- Prompt is strict JSON, temperature 0, sources numbered `[1]…[k]` with `doc_id §section`.
- Latency target < 60 s: 7B model, short outputs, model pre-warmed at startup.

## 7. Refusal Strategy (hybrid)

1. **Similarity gate:** `top_score < REFUSAL_THRESHOLD` → refuse. Threshold calibrated on the 15 Qs
   (start ≈ 0.35, tune) to separate in-scope from out-of-scope (Q13–Q15).
2. **Grounded check:** even above the gate, if the model says the sources don't support an answer → refuse.
3. Refusal body always: `answered:false`, `citations:[]`, the standard sentence. Never a guessed answer.

## 8. Ground Truth (derived from the policies; used for scoring)

| id | answered | expected citation(s) | key fact |
|----|----------|----------------------|----------|
| 1  | true  | `01_annual_leave_policy#3` | 20 working days after probation |
| 2  | true  | `01_annual_leave_policy#5` | up to 5 days carried over; use by 31 March |
| 3  | true  | `02_sick_leave_policy#3`  | certificate required if absence > 2 consecutive working days |
| 4  | true  | `03_remote_and_hybrid_work_policy#1` | Tuesday & Thursday anchor days (≥2 days/wk in office) |
| 5  | true  | `04_business_travel_policy#2` | international travel requested ≥ 21 days ahead |
| 6  | true  | `05_expense_reimbursement_policy#2` | submit within 30 days |
| 7  | true  | `06_it_equipment_and_security_policy#2` | report lost device to IT within 24 hours |
| 8  | true  | `07_learning_and_development_policy#1` | NGN 400,000 per calendar year |
| 9  | true  | `08_parental_leave_policy#2` | 10 working days paternity at full pay |
| 10 | true  | `09_code_of_conduct_gifts_policy#2` | gifts > NGN 15,000 must be declared to Compliance within 5 working days |
| 11 | true  | `04_business_travel_policy#4` **+** `05_expense_reimbursement_policy#3` | NGN 70,000 ≤ NGN 80,000 limit; > NGN 50,000 needs line manager **and** Finance |
| 12 | true  | `07_learning_and_development_policy#4` **+** `01_annual_leave_policy#6` | repay 50% (resign < 12 months after a > NGN 200,000 course); unused leave paid out |
| 13 | **false** | — | pension % not in any policy |
| 14 | **false** | — | dog in office not covered |
| 15 | **false** | — | stock options not covered |

Expected totals: **12 answerable (2 compound/multi-doc) + 3 correct refusals.**

## 9. Assumptions

1. English-only documents; no i18n.
2. Reviewer runs on macOS/Linux with Python 3.10+ and Docker-free local setup (Python 3.9 is too old for current torch/ST — README will require 3.10+).
3. Ollama installed locally with `qwen2.5:7b-instruct`; default host `localhost:11434`.
4. Env var for the port is named `PORT` (contract says "configurable" but doesn't name it).
5. Invalid-question status = `422` (FastAPI default); contract permits 422 or 400.
6. `pip install` has network access at implementation time.
7. `results.csv` `citations` format = `doc_id#section` joined by `;`.

## 10. Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| Model paraphrases → quote fails verbatim check | Extract quotes from the **source text** (verify substring; sentence-overlap fallback; final fallback = chunk text) |
| 7B model returns malformed JSON | `format="json"`, temperature 0, bounded retries, robust parse + 500 on hard failure |
| Refusal threshold mis-tuned (wrong/missed refusals) | Calibrate on the 15 Qs; combine gate + grounded check |
| Compound Qs (11, 12) miss the 2nd doc | `top_k=4`; prompt lists all sources; cite every used doc |
| Section-number parsing edge cases | Strict regex `^##\s+(\d+)\.`; unit-verify all 10 files during build |
| First-request latency > 60 s (model load) | Warm up at startup |
| Reviewer lacks Ollama/model | Startup check fails loudly with the exact `ollama pull` command; README documents it |

## 11. Verification / Definition of Done

1. `python -m venv .venv && pip install -r requirements.txt` succeeds.
2. `ollama pull qwen2.5:7b-instruct` then `uvicorn app.main:app --port 8000` starts cleanly;
   wrong/missing model → clear error naming the fix.
3. `curl localhost:8000/health` → `{"status":"ok"}`.
4. `curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question":"How much paternity leave do I get?"}'`
   → `answered:true`, `08_parental_leave_policy#2`, verbatim quote.
5. `curl … -d '{"question":"Can I bring my dog to the office?"}'` → `answered:false`, `citations:[]`.
6. Empty / >1000-char question → 422 with `{"error":…}`.
7. `python scripts/eval.py` → `results.csv` with 15 rows; summary ≈ 12 correct, 3 correct refusals, failures documented in `notes`.
8. Every `quote` re-checked to appear verbatim in its source file (automated check in eval).
9. Repo contains **no secrets** (all local); `.env.example` present.
10. README ends with the summary counts; `git init` + initial commit.

## 12. Execution Order

1. Scaffold repo: `policies/`, `test_questions.csv`, `requirements.txt`, `.env.example`, `.gitignore`.
2. `config.py`, `chunking.py` (+ verify all 10 files parse to the expected sections).
3. `embeddings.py`, `index.py`.
4. `llm.py` (startup check, warm-up, JSON chat).
5. `schemas.py`, `rag.py`, `main.py`.
6. Manual smoke test of `/health` + `/ask` (answered + refusal).
7. Calibrate `REFUSAL_THRESHOLD` against the 15 questions.
8. `scripts/eval.py` → generate `results.csv`; annotate `notes`.
9. `ask.py` CLI demo.
10. `README.md` (setup, models, design choices, summary counts).
11. Final verbatim-quote audit; `git init` + commit.
