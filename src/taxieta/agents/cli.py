"""`python -m taxieta.agents.cli lifecycle --month 2025-01` - run an agent from the terminal."""

from __future__ import annotations

import argparse
import json
import logging


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lc = sub.add_parser("lifecycle")
    lc.add_argument("--month", required=True)
    dq = sub.add_parser("data-quality")
    dq.add_argument("--month", required=True)
    ch = sub.add_parser("ask")
    ch.add_argument("question")
    a = ap.parse_args()

    if a.cmd == "lifecycle":
        from taxieta.agents.lifecycle import run_lifecycle

        out: dict = dict(run_lifecycle(a.month))
    elif a.cmd == "data-quality":
        from taxieta.agents.data_quality import build_data_quality_graph

        out = dict(build_data_quality_graph().invoke({"month": a.month}))
    else:
        from taxieta.agents.copilot import ask

        out = {"answer": ask(a.question)}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
