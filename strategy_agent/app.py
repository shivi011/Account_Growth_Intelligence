from __future__ import annotations

import argparse
import json
import logging

from dotenv import load_dotenv

from graph import build_graph
from models import StrategyAgentInput


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research a company's strategic direction.")
    parser.add_argument("--company", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--time-horizon")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    request = StrategyAgentInput(
        company=args.company, question=args.question, time_horizon=args.time_horizon
    )
    initial_state = request.model_dump() | {
        "research_queries": [], "sources": [], "evidence": [],
        "strategic_signals": [], "final_output": {},
    }
    result = build_graph().invoke(initial_state)
    print(json.dumps(result["final_output"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
