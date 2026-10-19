"""
Side-by-side benchmark: Balanced against Ultra.

Ultra mode trades time for a far larger writing model. Whether that
trade is worth it is an empirical question, so this asks both modes the
same questions and records what each one cost and produced: wall time,
tools used, tokens, whether the answer survived grounding or fell back
to verified-evidence text, and the answer itself.

Run it by hand, overnight - a Ultra answer can take an hour or more:

    .venv/Scripts/python tests/ultra_benchmark.py
    .venv/Scripts/python tests/ultra_benchmark.py --modes ultra --only 1,4

Needs Ollama, the internet for the web cases, and ATHENA_ULTRA_MODEL_PATH
set for Ultra. Results go to workspace/ultra_benchmark.md, written after
every answer so an interrupted run keeps what it finished.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import WORKSPACE_DIR
from core.agent import MODES, PROGRESS, Agent, Stopped
from models.ollama_model import USAGE
from services.conversation_store import ConversationStore


QUESTIONS = [
    # Needs no tools: the writer alone.
    "Explain why the sky is blue in a short paragraph.",
    # Dedicated live-data tools.
    "What's the weather in London right now?",
    "Convert 250 US dollars to Indian rupees at today's rate.",
    "What is Microsoft's share price today?",
    # Open web research.
    "What is the latest stable version of Python?",
    "Who won the most recent Formula 1 race?",
    # The user's own files.
    f"Summarise {ROOT / 'README.md'} in four sentences.",
    "Which document in this project explains how Athena verifies answers against evidence?",
    # Several tools in one question.
    f"Read {ROOT / 'docs' / 'architecture.md'} and tell me which public services Athena contacts, then check the weather in Tokyo.",
    # Reasoning over gathered evidence.
    f"Based on {ROOT / 'SECURITY.md'}, what are the three most important risks of using Athena with sensitive files?",
]

# Text the grounding pipeline substitutes when a draft fails verification.
_FALLBACK_MARKERS = (
    "couldn't find that in what i looked up",
    "here is what the verified evidence says",
    "i couldn't work that out",
)


def _cell(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[:limit] + "..."


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m {seconds % 60:02d}s"


def run_one(agent: Agent, question: str) -> dict:
    agent.new_conversation()
    USAGE.reset()
    PROGRESS.start_turn()

    started = time.perf_counter()

    try:
        answer = agent.respond(question)
        error = ""
    except Stopped:
        answer, error = "", "stopped"
    except Exception as exc:
        answer, error = "", f"{type(exc).__name__}: {exc}"
    finally:
        tools = list(PROGRESS.tools)
        PROGRESS.clear()

    return {
        "seconds": time.perf_counter() - started,
        "tools": tools,
        "calls": USAGE.calls,
        "read": USAGE.prompt_read,
        "written": USAGE.output_tokens,
        "fallback": any(m in answer.lower() for m in _FALLBACK_MARKERS),
        "answer": answer,
        "error": error,
    }


def write_report(path: Path, rows: list):
    lines = [
        "# Athena: Balanced vs Ultra",
        "",
        "| # | Mode | Time | Tools | Model calls | Tokens read / written | Grounded | Answer |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for row in rows:
        r = row["result"]
        grounded = "error" if r["error"] else ("fallback" if r["fallback"] else "yes")
        lines.append(
            f"| {row['index']} | {row['mode']} | {_duration(r['seconds'])} | "
            f"{', '.join(r['tools']) or '-'} | {r['calls']} | "
            f"{r['read']} / {r['written']} | {grounded} | "
            f"{_cell(r['error'] or r['answer'])} |"
        )

    lines += ["", "## Questions", ""]
    lines += [f"{i}. {q}" for i, q in enumerate(QUESTIONS, 1)]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--modes", default="balanced,ultra",
                        help="comma-separated modes to compare")
    parser.add_argument("--only", default="",
                        help="comma-separated question numbers, e.g. 1,4")
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    missing = [m for m in modes if m not in MODES]

    if missing:
        sys.exit(f"Unknown or unconfigured mode(s): {missing}. "
                 "Ultra needs ATHENA_ULTRA_MODEL_PATH in .env.")

    picked = (
        [int(n) for n in args.only.split(",") if n.strip()]
        if args.only else list(range(1, len(QUESTIONS) + 1))
    )

    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    report = WORKSPACE_DIR / "ultra_benchmark.md"
    rows = []

    # A throwaway store, so benchmark turns never appear in the sidebar.
    with tempfile.TemporaryDirectory() as scratch:
        agent = Agent(mode=modes[0], store=ConversationStore(Path(scratch)))

        try:
            for mode in modes:
                agent.set_mode(mode)

                for index in picked:
                    question = QUESTIONS[index - 1]
                    print(f"\n=== [{mode}] Q{index}: {question}")

                    result = run_one(agent, question)
                    rows.append({"index": index, "mode": mode, "result": result})

                    print(f"--- {_duration(result['seconds'])}, tools={result['tools']}, "
                          f"fallback={result['fallback']} {result['error']}")
                    write_report(report, rows)
        finally:
            agent.shutdown()

    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
