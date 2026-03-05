from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

import aiohttp
from tqdm.asyncio import tqdm_asyncio

from qa_pipeline.dataset_utils import flatten_dataset
from qa_pipeline.io_utils import load_json, save_json


ALLOWED_TYPES = {"direct_answer", "explanation", "hint", "template", "invalid"}

PROMPT_TEMPLATE = """
You are a strict and precise classifier for educational QA datasets.
You will ONLY classify and clean the provided expected_result.
Do NOT add, invent, or remove meaning. Do NOT output any text outside the requested JSON.

QUESTION:
{question}

EXPECTED_RESULT:
{expected}

Task:
1. Classify expected_result into exactly one type:
- direct_answer
- explanation
- hint
- template
- invalid

2. Rewrite expected_result into clean_form according to its type.

Rules:
- Output JSON only.
- JSON keys: type, clean_form.
- Preserve meaning, do not hallucinate.
"""


@dataclass
class ClassifyConfig:
    openai_api_key: str
    model: str = "gpt-4o-mini"
    concurrency: int = 7
    retries: int = 3


def _extract_json(content: str) -> dict:
    content = content.strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", content)
    if not match:
        raise json.JSONDecodeError("No JSON object found", content, 0)
    return json.loads(match.group(0))


async def _classify_item(
    session: aiohttp.ClientSession,
    config: ClassifyConfig,
    question: str,
    expected: str,
) -> tuple[str, str]:
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": "You classify QA dataset strictly."},
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(question=question, expected=expected),
            },
        ],
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {config.openai_api_key}"}

    for attempt in range(1, config.retries + 1):
        try:
            async with session.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=60,
            ) as resp:
                resp.raise_for_status()
                result = await resp.json()
                content = result["choices"][0]["message"]["content"]
                data = _extract_json(content)

                item_type = str(data.get("type", "invalid")).strip()
                clean_form = str(data.get("clean_form", ""))
                if item_type not in ALLOWED_TYPES:
                    item_type = "invalid"
                return item_type, clean_form
        except Exception:
            if attempt == config.retries:
                return "invalid", ""
            await asyncio.sleep(1.5 * attempt)

    return "invalid", ""


async def run_classification(
    input_path: str,
    output_dir: str,
    config: ClassifyConfig,
) -> None:
    data = load_json(input_path)
    records = flatten_dataset(data)

    buckets: dict[str, list[dict]] = {key: [] for key in ALLOWED_TYPES}
    semaphore = asyncio.Semaphore(config.concurrency)

    async with aiohttp.ClientSession() as session:

        async def handle_item(item: dict) -> None:
            async with semaphore:
                item_type, clean_form = await _classify_item(
                    session,
                    config,
                    item.get("question", ""),
                    item.get("expected_result", ""),
                )

                out = {
                    "question": item.get("question", ""),
                    "expected_result": item.get("expected_result", ""),
                    "clean_form": clean_form,
                    "class_name": item.get("class_name", ""),
                    "subject": item.get("subject", ""),
                    "lesson": item.get("lesson", ""),
                    "type": item_type,
                }
                buckets[item_type].append(out)

        tasks = [handle_item(item) for item in records]
        for done in tqdm_asyncio.as_completed(tasks, total=len(tasks), desc="Classifying"):
            await done

    for item_type, items in buckets.items():
        save_json(f"{output_dir}/{item_type}.json", items)

    merged = []
    for item_type in sorted(buckets.keys()):
        merged.extend(buckets[item_type])
    save_json(f"{output_dir}/all_classified.json", merged)
