# Company Policy Q&A Assistant (RAG with citations)

A small, fully-local Retrieval-Augmented Generation service that answers employee
questions using **only** the ten provided policy documents, cites the exact source of
every fact, and **refuses honestly** when the answer is not in the documents.

- `GET /health` → `{"status":"ok"}`
- `POST /ask` → `{question, answered, answer, citations:[{doc_id, section, quote}]}`

No cloud keys, no database, no Docker, no UI. Generation runs locally via **Ollama**;
retrieval uses **sentence-transformers** embeddings with an in-memory **NumPy cosine** index.

---

## 1. Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.9 – 3.11 | See the Intel-macOS note below. |
| [Ollama](https://ollama.com) | Local generation. Must be running. |
| An Ollama model | Default `qwen2.5:7b-instruct` (any chat model works). |
| Network (first run only) | To download the embedding model once. |

> **Intel macOS note.** On Intel (`x86_64`) Macs, PyTorch's last build with macOS
> x86_64 wheels is **2.2.2**, which only supports Python **≤ 3.11**. This project
> therefore pins `torch==2.2.2` / `numpy==1.26.4` and runs on Python 3.9–3.11.
> On Apple Silicon / Linux you can relax those pins to the latest versions.

---

## 2. Setup

```bash
# 1. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Start Ollama (in another terminal) and pull the model
ollama serve            # if not already running as a service
ollama pull qwen2.5:7b-instruct

# 3. Configure (optional) — copy the example and edit
cp .env.example .env

# 4. Run the service
uvicorn app.main:app --port 8000
```

The app loads the index and checks Ollama at startup. If Ollama is unreachable or the
model is missing it **fails loudly** with the exact command to fix it (rather than
serving broken answers).

### Smoke test

```bash
curl localhost:8000/health
# {"status":"ok"}

curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}'

curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"Can I bring my dog to the office?"}'
# {"question":"...","answered":false,"answer":"The policy documents do not contain information about this.","citations":[]}
```

---

## 3. Configuration

All settings are environment variables (defaults in `app/config.py`, documented in
`.env.example`):

| Variable | Default | Meaning |
|----------|---------|---------|
| `PORT` | `8000` | HTTP port (contract default; configurable). |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint. |
| `OLLAMA_MODEL` | `qwen2.5:7b-instruct` | Generation model. |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers embedding model. |
| `TOP_K` | `6` | Number of sections retrieved per question. |
| `REFUSAL_THRESHOLD` | `0.35` | Cosine gate below which we refuse without calling the LLM. |
| `DOCS_DIR` | `policies` | Folder of policy markdown files. |
| `REQUEST_TIMEOUT_S` | `55` | Hard per-request budget, enforced on the Ollama call (contract: < 60 s). |

---

## 4. Design choices (and why)

**Chunking — one chunk per `## N.` section.** The policies are short and already
organised into numbered sections, and the contract wants citations as
`doc_id` + section *number*. Splitting on `^##\s+(\d+)\.` yields ~48 chunks and makes
`section` a perfectly reliable field. The chunk body is stored **verbatim**, so any quote
taken from it is guaranteed to exist in the source file.

**Embeddings — `all-MiniLM-L6-v2`.** Small (~90 MB), fast on CPU, no API key, and good
enough for 48 short chunks. Vectors are L2-normalised so cosine similarity is a plain dot
product.

**Retrieval — in-memory NumPy cosine, `top_k=4`.** With ~48 chunks a vector database is
pure overhead. `top_k=4` gives compound questions (which span two documents) room to
retrieve both relevant sections.

**Generation — local Ollama, temperature 0, JSON-constrained.** The prompt lists the
retrieved sections numbered `[1]…[k]` with their `doc_id`/`section`, and asks the model to
return strict JSON (`answered`, `answer`, `used`, `quotes`). `format="json"` plus
temperature 0 keeps the output parseable and deterministic.

**Citations are extracted from the source, never trusted from the model.** This is the
subtle but important part: the model proposes a quote, but we verify it as a *verbatim
substring* of the source chunk (markdown/whitespace normalised). If it doesn't match, we
fall back to the source sentence with the highest token overlap, and finally to the whole
chunk. This guarantees the contract's "copied verbatim" requirement even when the model
paraphrases.

**Hybrid refusal.** Two independent guards:
1. a **similarity gate** — if the best cosine score is below `REFUSAL_THRESHOLD`, refuse
   without calling the LLM; and
2. a **grounded-generation check** — even above the gate, if the model says the sources
   don't support an answer (or produces no usable citation), we refuse.

A failed request is never turned into a fake refusal: LLM/parse errors surface as HTTP 500
with `{"error": ...}`. Every Ollama call is bounded by `REQUEST_TIMEOUT_S` (55 s), so a
stalled generation returns a 500 instead of hanging past the contract's 60 s limit.

---

## 5. Evaluation

`scripts/eval.py` runs all 15 questions from `test_questions.csv` and writes `results.csv`
(`id,question,answered,answer,citations,outcome,notes`).

```bash
# With the service running:
python scripts/eval.py

# Or entirely in-process (no HTTP):
python scripts/eval.py --offline
```

`outcome` uses the required enum:
`correct · partially_correct · incorrect · correct_refusal · wrong_refusal · missed_refusal`.
Scoring is deterministic against the ground truth derived from the policies (key fact
present **and** the expected `doc_id#section` cited). The eval also re-checks that every
returned `quote` appears verbatim in its source file.

### CLI demo

```bash
python ask.py "What is the deadline for submitting an expense claim?"
```

---

## 6. Project layout

```
app/
  config.py      env-driven settings
  chunking.py    markdown -> section chunks (doc_id, section, heading, text)
  embeddings.py  sentence-transformers wrapper (lazy, normalised)
  index.py       in-memory cosine index + search
  llm.py         Ollama client: readiness check, warm-up, JSON chat
  rag.py         retrieve -> gate -> generate -> verified citations
  schemas.py     pydantic request/response models
  main.py        FastAPI app (GET /health, POST /ask)
policies/            the 10 policy documents
scripts/eval.py      runs the 15 questions -> results.csv
ask.py               CLI demo
test_questions.csv   the 15 assessment questions
results.csv          evaluation output
```

---

## 7. Results

Full run of `scripts/eval.py` over HTTP against the running service. Generation used
**`qwen2.5:3b-instruct`** on CPU (the machine-local `.env` override; the repo default is
the larger `qwen2.5:7b-instruct`), embeddings `all-MiniLM-L6-v2`, `TOP_K=6`,
`REFUSAL_THRESHOLD=0.35`. All 15 rows are in [`results.csv`](file:///Users/mac/P_Project2/results.csv).

| Outcome | Count |
|---------|-------|
| `correct` | 11 |
| `partially_correct` | 1 |
| `incorrect` | 0 |
| `correct_refusal` | 3 |
| `wrong_refusal` | 0 |
| `missed_refusal` | 0 |

**What works.** Q1–Q10 and Q12: the expected `doc_id#section` is cited and the key fact is
present — including the compound Q12, which correctly cites two documents
(`07_learning_and_development_policy#4` + `01_annual_leave_policy#6`). Q13–Q15 are refused
correctly: Q13/Q14 by the similarity gate, Q15 (score above `0.35` but no supporting fact)
by the grounded-generation check. **Every returned `quote` was independently re-verified to
appear verbatim in its source file** (0 quote failures).

**The one failure — Q11 (`partially_correct`).** Both required sections are retrieved and
cited (`04_business_travel_policy#4` + `05_expense_reimbursement_policy#3`), and the answer
correctly confirms the NGN 70,000/night hotel is within the NGN 80,000 limit. But it states
the approval rule incompletely: it names the **line manager** and omits **Finance**, which
`05_expense_reimbursement_policy#3` requires for items above NGN 50,000. The root cause is
the 3B model truncating a two-part answer — **not** retrieval (both sections were in the
prompt): a separate run of the identical question on the same build produced the fully
correct "line manager **and** Finance" answer. A larger model (the repo default
`qwen2.5:7b-instruct`) or an explicit "answer every part of a multi-part question" prompt
instruction is the obvious next step. The `notes` column in `results.csv` records this.

**Latency.** Each question took ~12–20 s under the load of the dev machine — well inside the
contract's 60 s budget (the model is pre-warmed at startup; `REQUEST_TIMEOUT_S=55`).

---

## 8. Ground truth

Derived from the policy documents (used by the evaluator):

| id | answered | expected citation(s) | key fact |
|----|----------|----------------------|----------|
| 1  | yes | `01_annual_leave_policy#3` | 20 working days after probation |
| 2  | yes | `01_annual_leave_policy#5` | up to 5 days carried over; use by 31 March |
| 3  | yes | `02_sick_leave_policy#3` | medical certificate if absence > 2 consecutive working days |
| 4  | yes | `03_remote_and_hybrid_work_policy#1` | Tuesday & Thursday anchor days |
| 5  | yes | `04_business_travel_policy#2` | international travel requested 21 days ahead |
| 6  | yes | `05_expense_reimbursement_policy#2` | submit within 30 days |
| 7  | yes | `06_it_equipment_and_security_policy#2` | report lost device to IT within 24 hours |
| 8  | yes | `07_learning_and_development_policy#1` | NGN 400,000 per calendar year |
| 9  | yes | `08_parental_leave_policy#2` | 10 working days paternity at full pay |
| 10 | yes | `09_code_of_conduct_gifts_policy#2` | gifts > NGN 15,000 declared to Compliance |
| 11 | yes | `04_business_travel_policy#4` + `05_expense_reimbursement_policy#3` | ≤ NGN 80,000/night; > NGN 50,000 needs line manager + Finance |
| 12 | yes | `07_learning_and_development_policy#4` + `01_annual_leave_policy#6` | repay 50%; unused leave paid out |
| 13 | no  | — | pension contribution not covered |
| 14 | no  | — | office pets not covered |
| 15 | no  | — | stock options not covered |
