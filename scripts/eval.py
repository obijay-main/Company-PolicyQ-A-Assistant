#!/usr/bin/env python3
"""Run all 15 assessment questions and write results.csv.

Usage:
    python scripts/eval.py                 # call the running service over HTTP
    python scripts/eval.py --offline       # run the pipeline in-process
"""

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.chunking import load_chunks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_CSV = ROOT / "test_questions.csv"
RESULTS_CSV = ROOT / "results.csv"

# --- Ground truth (derived from the policy documents) -------------------------
# answered: should the assistant answer?
# cites:    the doc_id#section pairs that must all be present.
# groups:   every group must match at least one alternative (case-insensitive)
#           substring of the answer for the key fact to count as covered.
EXPECTED = {
    "1": {"answered": True, "cites": [("01_annual_leave_policy", "3")],
          "groups": [["20"], ["working day"]], "fact": "20 working days after probation"},
    "2": {"answered": True, "cites": [("01_annual_leave_policy", "5")],
          "groups": [["5"], ["31 march"]], "fact": "up to 5 days carried over, used by 31 March"},
    "3": {"answered": True, "cites": [("02_sick_leave_policy", "3")],
          "groups": [["2"], ["consecutive"]], "fact": "certificate if absence > 2 consecutive working days"},
    "4": {"answered": True, "cites": [("03_remote_and_hybrid_work_policy", "1")],
          "groups": [["tuesday"], ["thursday"]], "fact": "Tuesday & Thursday anchor days"},
    "5": {"answered": True, "cites": [("04_business_travel_policy", "2")],
          "groups": [["21"]], "fact": "international travel requested 21 days ahead"},
    "6": {"answered": True, "cites": [("05_expense_reimbursement_policy", "2")],
          "groups": [["30"]], "fact": "submit within 30 days"},
    "7": {"answered": True, "cites": [("06_it_equipment_and_security_policy", "2")],
          "groups": [["24"], ["hour"]], "fact": "report lost device to IT within 24 hours"},
    "8": {"answered": True, "cites": [("07_learning_and_development_policy", "1")],
          "groups": [["400,000", "400000"]], "fact": "NGN 400,000 per calendar year"},
    "9": {"answered": True, "cites": [("08_parental_leave_policy", "2")],
          "groups": [["10"], ["working day"]], "fact": "10 working days paternity at full pay"},
    "10": {"answered": True, "cites": [("09_code_of_conduct_gifts_policy", "2")],
           "groups": [["15,000", "15000"], ["declar"]],
           "fact": "gifts > NGN 15,000 must be declared to Compliance"},
    "11": {"answered": True,
           "cites": [("04_business_travel_policy", "4"), ("05_expense_reimbursement_policy", "3")],
           "groups": [["80,000", "80000"], ["50,000", "50000"], ["finance"]],
           "fact": "within NGN 80,000/night; > NGN 50,000 needs line manager and Finance"},
    "12": {"answered": True,
           "cites": [("07_learning_and_development_policy", "4"), ("01_annual_leave_policy", "6")],
           "groups": [["50%", "50 %", "half"], ["paid out", "pay out", "payout", "final salary"]],
           "fact": "repay 50%; unused annual leave paid out"},
    "13": {"answered": False, "cites": [], "groups": [], "fact": "pension % not in any policy"},
    "14": {"answered": False, "cites": [], "groups": [], "fact": "office pets not covered"},
    "15": {"answered": False, "cites": [], "groups": [], "fact": "stock options not covered"},
}


def _load_questions():
    with QUESTIONS_CSV.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _source_lookup():
    """(doc_id, section) -> normalized section text, for verbatim quote checks."""
    from app.rag import _normalize  # reuse the same normalization as the pipeline

    lookup = {}
    for chunk in load_chunks(config.DOCS_DIR):
        lookup[(chunk.doc_id, chunk.section)] = _normalize(chunk.text)
    return lookup


def _ask_http(question, base_url):
    payload = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.REQUEST_TIMEOUT_S + 15) as response:
        return json.loads(response.read().decode("utf-8"))


def make_asker(base_url, offline):
    if offline:
        from app.llm import ensure_ready, warmup
        from app.rag import Rag

        ensure_ready()
        warmup()
        rag = Rag()

        def ask(question):
            return rag.answer(question).model_dump()

        return ask

    def ask(question):
        return _ask_http(question, base_url)

    return ask


def _fact_covered(answer, groups):
    text = answer.lower()
    return all(any(alt in text for alt in group) for group in groups)


def score(row_id, expected, result, source_lookup):
    answered = bool(result.get("answered"))
    answer = result.get("answer") or ""
    citations = result.get("citations") or []
    cite_keys = [(c["doc_id"], c["section"]) for c in citations]

    issues = []
    for citation in citations:
        key = (citation["doc_id"], citation["section"])
        source = source_lookup.get(key)
        if source is None:
            issues.append(f"citation {key[0]}#{key[1]} not found in sources")
        else:
            from app.rag import _normalize

            if _normalize(citation["quote"]) not in source:
                issues.append(f"quote not verbatim for {key[0]}#{key[1]}")

    if not expected["answered"]:
        if answered:
            return "missed_refusal", "Answered a question the documents do not cover.", issues
        return "correct_refusal", "Correctly refused; no supporting policy.", issues

    if not answered:
        return "wrong_refusal", f"Refused answerable question ({expected['fact']}).", issues

    fact_ok = _fact_covered(answer, expected["groups"])
    cite_ok = all(c in cite_keys for c in expected["cites"])
    missing_cites = [f"{d}#{s}" for d, s in expected["cites"] if (d, s) not in cite_keys]

    if fact_ok and cite_ok:
        return "correct", f"Key fact present; cited {expected['cites']}.", issues
    if fact_ok or cite_ok:
        notes = []
        if not fact_ok:
            notes.append("key fact missing/incorrect")
        if not cite_ok:
            notes.append("missing citation(s): " + ", ".join(missing_cites))
        return "partially_correct", "; ".join(notes), issues
    return "incorrect", "Key fact missing and citations wrong.", issues


def main():
    parser = argparse.ArgumentParser(description="Evaluate the policy assistant.")
    parser.add_argument("--base-url", default=f"http://localhost:{config.PORT}")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    questions = _load_questions()
    source_lookup = _source_lookup()

    try:
        ask = make_asker(args.base_url, args.offline)
    except Exception as exc:  # pragma: no cover - startup failures
        print(f"ERROR: could not initialise pipeline: {exc}", file=sys.stderr)
        return 1

    rows = []
    counts = {}
    for item in questions:
        question_id = str(item["id"]).strip()
        question = item["question"].strip()
        expected = EXPECTED[question_id]

        try:
            result = ask(question)
        except Exception as exc:
            rows.append({
                "id": question_id, "question": question, "answered": "",
                "answer": f"ERROR: {exc}", "citations": "", "outcome": "incorrect",
                "notes": f"request failed: {exc}",
            })
            counts["incorrect"] = counts.get("incorrect", 0) + 1
            print(f"[{question_id}] ERROR: {exc}")
            continue

        outcome, note, issues = score(question_id, expected, result, source_lookup)
        if issues:
            note = (note + " | " if note else "") + "; ".join(issues)
        citations = result.get("citations") or []
        cite_str = ";".join(f"{c['doc_id']}#{c['section']}" for c in citations)

        rows.append({
            "id": question_id, "question": question,
            "answered": str(bool(result.get("answered"))).lower(),
            "answer": result.get("answer") or "",
            "citations": cite_str, "outcome": outcome, "notes": note,
        })
        counts[outcome] = counts.get(outcome, 0) + 1
        print(f"[{question_id}] {outcome}  {cite_str}")

    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n--- Summary ---")
    for key in ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]:
        if counts.get(key):
            print(f"{key}: {counts[key]}")
    print(f"\nWrote {len(rows)} rows to {RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
