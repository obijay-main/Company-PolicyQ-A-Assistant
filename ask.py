#!/usr/bin/env python3
"""CLI demo: ask the Company Policy Q&A Assistant.

Usage:
    python ask.py "How much paternity leave do I get?"
    python ask.py                 # interactive prompt

Posts to the running service; falls back to running the pipeline in-process
if the server is not reachable.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

from app import config


def ask_http(question: str, base_url: str) -> dict:
    payload = json.dumps({"question": question}).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=config.REQUEST_TIMEOUT_S + 15) as response:
        return json.loads(response.read().decode("utf-8"))


def ask_local(question: str) -> dict:
    from app.llm import ensure_ready, warmup
    from app.rag import Rag

    ensure_ready()
    warmup()
    rag = Rag()
    return rag.answer(question).model_dump()


def print_result(result: dict) -> None:
    print()
    print("Answer:", result.get("answer"))
    citations = result.get("citations") or []
    if citations:
        print("Citations:")
        for citation in citations:
            print(f"  - {citation['doc_id']}#{citation['section']}: \"{citation['quote']}\"")
    else:
        print("Citations: (none)")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the Company Policy Q&A Assistant.")
    parser.add_argument("question", nargs="*", help="Question to ask (omit for interactive mode).")
    parser.add_argument(
        "--base-url",
        default=f"http://localhost:{config.PORT}",
        help="Base URL of the running service.",
    )
    parser.add_argument("--offline", action="store_true", help="Skip HTTP and run in-process.")
    args = parser.parse_args()

    questions = [" ".join(args.question)] if args.question else []
    if not questions:
        try:
            questions = [input("Question: ").strip()]
        except (EOFError, KeyboardInterrupt):
            return 1

    for question in questions:
        if not question:
            continue
        try:
            result = ask_local(question) if args.offline else ask_http(question, args.base_url)
        except urllib.error.URLError:
            print("(service not reachable over HTTP, running in-process)", file=sys.stderr)
            result = ask_local(question)
        print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
