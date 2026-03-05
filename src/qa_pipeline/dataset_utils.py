from __future__ import annotations

from collections import defaultdict
from typing import Any


def flatten_dataset(data: Any) -> list[dict]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]

    if not isinstance(data, dict):
        raise ValueError("Input dataset must be a list or nested dict")

    flat: list[dict] = []
    for subject, classes in data.items():
        if not isinstance(classes, dict):
            continue
        for class_name, items in classes.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                row = dict(item)
                row.setdefault("subject", subject)
                row.setdefault("class_name", class_name)
                flat.append(row)
    return flat


def to_nested_dataset(
    items: list[dict],
    use_clean_form: bool = False,
    default_type: str = "unknown",
) -> dict[str, dict[str, list[dict]]]:
    grouped: defaultdict[str, defaultdict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for item in items:
        subject = item.get("subject", "unknown_subject")
        class_name = item.get("class_name", "unknown_class")

        expected_result = item.get("expected_result", "")
        clean_form = item.get("clean_form", "")
        if use_clean_form and clean_form:
            expected_result = clean_form

        grouped[subject][class_name].append(
            {
                "question": item.get("question", ""),
                "expected_result": expected_result,
                "lesson": item.get("lesson", ""),
                "type": item.get("type", default_type),
            }
        )

    return {subject: dict(classes) for subject, classes in grouped.items()}


def merge_nested_dataset(base_data: dict, extra_data: dict) -> dict:
    merged = dict(base_data)

    for subject, classes in extra_data.items():
        if subject not in merged:
            merged[subject] = classes
            continue

        for class_name, items in classes.items():
            if class_name not in merged[subject]:
                merged[subject][class_name] = list(items)
            else:
                merged[subject][class_name].extend(items)

    return merged
