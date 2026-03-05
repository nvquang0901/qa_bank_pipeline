import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qa_pipeline.steps.upsert_qdrant import UpsertConfig, run_upsert


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upsert QA dataset into Qdrant")
    parser.add_argument("--dataset", required=True, help="Nested dataset JSON path")
    parser.add_argument("--dense-model", required=True, help="Local dense embedding model path")
    parser.add_argument("--collection", default="qa_bank_collection_backup")
    parser.add_argument("--qdrant-url", default="http://100.65.71.50:6333/")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--dense-dim", type=int, default=1024)
    parser.add_argument("--timeout-sec", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = UpsertConfig(
        dataset_path=args.dataset,
        dense_model_path=args.dense_model,
        collection_name=args.collection,
        qdrant_url=args.qdrant_url,
        batch_size=args.batch_size,
        dense_dim=args.dense_dim,
        timeout_sec=args.timeout_sec,
    )
    run_upsert(cfg)


if __name__ == "__main__":
    main()
