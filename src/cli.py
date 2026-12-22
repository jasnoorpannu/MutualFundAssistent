from __future__ import annotations

import argparse
import sys

from .config import settings
from .generation.answerer import Answerer
from .generation.prompts import build_user_prompt
from .generation.llm import OllamaLLM
from .ingestion.build_kb import build as build_kb
from .market.mock_adapter import MockAdapter
from .rag.knowledge_base import build_index


def _reconfigure_stdout() -> None:
    """Allow currency symbols (e.g. Rs/₹) even on cp1252 consoles."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def _answerer(args) -> Answerer:
    adapter = MockAdapter() if getattr(args, "mock", False) else None
    interpreter = OllamaLLM()
    llm = interpreter if getattr(args, "llm", False) else False
    return Answerer(adapter=adapter, llm=llm, interpreter=interpreter)


def _print_answer(answer, show_trace: bool, show_context: bool = False) -> None:
    print("\nANSWER")
    print("-" * 60)
    print(answer.text)
    if answer.citations:
        print("\nSOURCES")
        for citation in answer.citations:
            print(f"  - {citation}")
    if show_context:
        print("\nCONTEXT")
        print(build_user_prompt(answer.parsed, answer.context) if answer.context else "No context assembled")
    if show_trace:
        print("\nTRACE")
        for step in answer.trace:
            print(f"  - {step}")
    print()


def cmd_ask(args) -> None:
    assistant = _answerer(args)
    try:
        for path in args.pdf:
            print(assistant.attach_pdf(path))
    except ValueError as exc:
        print(f"PDF attachment failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    _print_answer(assistant.answer(args.query), args.trace, args.context)


def _attach_interactive(assistant: Answerer, path: str) -> None:
    path = path.strip()
    if len(path) >= 2 and path[0] == path[-1] and path[0] in "\"'":
        path = path[1:-1]
    if not path:
        print("Usage: /upload <path>")
        return
    try:
        print(assistant.attach_pdf(path))
    except ValueError as exc:
        print(f"PDF attachment failed: {exc}")


def cmd_interactive(args) -> None:
    print("Investment Research Assistant (type 'exit' to quit)")
    assistant = _answerer(args)
    print("Attach PDF documents now, or press Enter to skip. You can also use /upload later.")
    while True:
        try:
            path = input("PDF path (Enter to continue): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if path.lower() in {"exit", "quit", "q"}:
            return
        if not path:
            break
        _attach_interactive(assistant, path)
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue
        if query.lower() == "/upload" or query.lower().startswith("/upload "):
            _attach_interactive(assistant, query[7:])
            continue
        answer = assistant.answer(query)
        _print_answer(answer, args.trace, args.context)


def cmd_rebuild(_args) -> None:
    rows, companies = build_kb(settings.source_pdf, settings.holdings_path, settings.companies_path)
    print(f"Rebuilt KB: {len(rows)} holdings, {len(companies)} companies")
    store = build_index()
    print(f"Rebuilt index: backend={store.mode}, documents={store.count()}")


def cmd_eval(args) -> None:
    from scripts.run_eval import run_eval

    report = run_eval(use_mock=args.mock)
    print(report)


def main() -> None:
    _reconfigure_stdout()
    parser = argparse.ArgumentParser(description="Context-aware investment research assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("query", nargs="+", help="Question to ask")
    ask.add_argument("--pdf", action="append", default=[], metavar="PATH", help="Attach a PDF")
    ask.add_argument("--mock", action="store_true", help="Use deterministic market data")
    ask.add_argument("--llm", action="store_true", help="Also use Ollama to phrase the answer")
    ask.add_argument("--trace", action="store_true", help="Show pipeline trace")
    ask.add_argument("--context", action="store_true", help="Show generator context")
    ask.set_defaults(func=cmd_ask)

    interactive = sub.add_parser("interactive", help="Interactive question loop")
    interactive.add_argument("--mock", action="store_true")
    interactive.add_argument("--llm", action="store_true")
    interactive.add_argument("--trace", action="store_true")
    interactive.add_argument("--context", action="store_true")
    interactive.set_defaults(func=cmd_interactive)

    rebuild = sub.add_parser("rebuild", help="Rebuild knowledge base and vector index")
    rebuild.set_defaults(func=cmd_rebuild)

    evaluate = sub.add_parser("eval", help="Run the evaluation set")
    evaluate.add_argument("--mock", action="store_true", help="Use deterministic market data")
    evaluate.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    if args.command == "ask":
        args.query = " ".join(args.query)
    args.func(args)


if __name__ == "__main__":
    main()
