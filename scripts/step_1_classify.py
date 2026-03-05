import argparse
import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qa_pipeline.steps.classify_expected_result import ClassifyConfig, run_classification


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify expected_result and write bucket files")
    parser.add_argument("--input", required=True, help="Input JSON path (list or nested dict)")
    parser.add_argument("--output-dir", required=True, help="Output directory for classified files")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--concurrency", type=int, default=7)
    parser.add_argument("--retries", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY")

    cfg = ClassifyConfig(
        openai_api_key=api_key,
        model=args.model,
        concurrency=args.concurrency,
        retries=args.retries,
    )
    asyncio.run(run_classification(args.input, args.output_dir, cfg))


if __name__ == "__main__":
    main()
