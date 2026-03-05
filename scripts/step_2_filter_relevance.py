import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qa_pipeline.steps.filter_relevance import RelevanceConfig, run_relevance_filter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter QA items by relevance")
    parser.add_argument("--input", required=True, help="Input JSON path (list or nested dict)")
    parser.add_argument("--output-dir", required=True, help="Output directory for keep/remove")
    parser.add_argument("--answer-field", default="expected_result", help="Field to evaluate as answer")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY")

    cfg = RelevanceConfig(
        openai_api_key=api_key,
        model=args.model,
        concurrency=args.concurrency,
        retries=args.retries,
    )
    asyncio.run(run_relevance_filter(args.input, args.output_dir, cfg, answer_field=args.answer_field))


if __name__ == "__main__":
    main()
