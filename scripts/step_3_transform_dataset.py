import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qa_pipeline.steps.transform_dataset import run_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transform flat QA list to nested dataset format")
    parser.add_argument("--input", required=True, help="Input JSON path")
    parser.add_argument("--output", required=True, help="Output nested JSON path")
    parser.add_argument("--use-clean-form", action="store_true", help="Use clean_form as expected_result")
    parser.add_argument("--merge-with", default=None, help="Optional existing nested dataset to merge")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_transform(
        input_path=args.input,
        output_path=args.output,
        use_clean_form=args.use_clean_form,
        merge_with_path=args.merge_with,
    )


if __name__ == "__main__":
    main()
