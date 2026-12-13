"""Command-line entrypoint for Talent Market Scout with HITL interrupt loop."""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Callable

from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from scout import config
from scout.graph import build_graph


def _collect_cli_input(payload: dict[str, Any]) -> Any:
    """Prompt the user in the terminal for clarify or approve_plan interrupts."""
    kind = payload.get("type")
    if kind == "clarify":
        questions = payload.get("questions", [])
        print("\nClarification needed:")
        answers: list[str] = []
        for idx, question in enumerate(questions, 1):
            print(f"  {idx}. {question}")
            answers.append(input("  Answer: ").strip())
        return answers

    if kind == "approve_plan":
        searches = payload.get("searches", [])
        print("\nPlanned searches:")
        print(json.dumps(searches, indent=2))
        choice = input("Approve plan? [Y/e(dit)]: ").strip().lower()
        if choice.startswith("e"):
            while True:
                edited_raw = input("Paste replacement JSON list (or object) of searches: ").strip()
                try:
                    parsed = json.loads(edited_raw)
                except json.JSONDecodeError as exc:
                    print(f"  Invalid JSON ({exc}); try again.")
                    continue
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if not isinstance(parsed, list) or not parsed:
                    print("  Provide a non-empty JSON list of search objects.")
                    continue
                return {"action": "edit", "searches": parsed}
        return {"action": "approve"}

    return input(f"\nResume ({kind}): ").strip()


def run_cli(
    role: str,
    location: str,
    *,
    seniority: str | None = None,
    remote: bool = False,
    currency: str | None = None,
    target: int = config.TARGET,
    auto_approve: bool = False,
    out_dir: Path | None = None,
    input_fn: Callable[[dict[str, Any]], Any] = _collect_cli_input,
) -> dict[str, Any]:
    """Run the compiled graph for a hiring request, handling interrupts until completion."""
    db_path = config.PREFS_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with SqliteStore.from_conn_string(str(db_path)) as store:
        store.setup()
        app = build_graph(store=store)
        thread_id = str(uuid.uuid4())
        cfg: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "max_concurrency": config.MAX_CONCURRENCY,
        }
        initial_state = {
            "request": {
                "role": role,
                "location": location,
                "seniority": seniority,
                "remote": remote,
                "currency": currency,
                "target": min(int(target), config.MAX_TARGET),
            },
            "auto_approve": auto_approve,
        }

        result = app.invoke(initial_state, cfg)
        while "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            resume_value = input_fn(payload)
            result = app.invoke(Command(resume=resume_value), cfg)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(
            json.dumps(result.get("brief", {}), indent=2),
            encoding="utf-8",
        )
        (out_dir / "brief.md").write_text(
            result.get("brief_markdown", ""),
            encoding="utf-8",
        )
        (out_dir / "questions.json").write_text(
            json.dumps(result.get("qa", []), indent=2),
            encoding="utf-8",
        )

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Talent Market Scout CLI")
    parser.add_argument("--role", required=True, help="Target job role")
    parser.add_argument("--location", required=True, help="Target city, region, or country")
    parser.add_argument("--seniority", default=None, help="Optional seniority filter")
    parser.add_argument("--remote", action="store_true", help="Prefer remote postings")
    parser.add_argument("--currency", default=None, help="Optional output currency (e.g. USD)")
    parser.add_argument("--target", type=int, default=config.TARGET, help="Target postings count")
    parser.add_argument("--auto-approve", action="store_true", help="Skip search plan approval pause")
    parser.add_argument("--out", type=Path, default=None, help="Directory for brief.json, brief.md, questions.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    result = run_cli(
        args.role,
        args.location,
        seniority=args.seniority,
        remote=args.remote,
        currency=args.currency,
        target=args.target,
        auto_approve=args.auto_approve,
        out_dir=args.out,
    )
    print(result.get("brief_markdown") or "No brief produced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
