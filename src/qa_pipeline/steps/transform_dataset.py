from __future__ import annotations

from qa_pipeline.dataset_utils import flatten_dataset, merge_nested_dataset, to_nested_dataset
from qa_pipeline.io_utils import load_json, save_json


def run_transform(
    input_path: str,
    output_path: str,
    use_clean_form: bool = False,
    merge_with_path: str | None = None,
) -> None:
    source = load_json(input_path)
    items = flatten_dataset(source)
    transformed = to_nested_dataset(items, use_clean_form=use_clean_form)

    if merge_with_path:
        existing = load_json(merge_with_path)
        transformed = merge_nested_dataset(existing, transformed)

    save_json(output_path, transformed)
