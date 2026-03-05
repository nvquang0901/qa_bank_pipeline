from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

import aiohttp
from tqdm.asyncio import tqdm_asyncio

from qa_pipeline.dataset_utils import flatten_dataset
from qa_pipeline.io_utils import load_json, save_json


PROMPT_TEMPLATE = """
You are a strict QA evaluator.
Evaluate whether EXPECTED_RESULT is truly relevant and useful for QUESTION.

QUESTION:
{question}

EXPECTED_RESULT:
{answer}

Return JSON only:
{
  "relevant": true or false,
  "reason": "short reason if false"
}
"""


@dataclass
class RelevanceConfig:
    openai_api_key: str
    model: str = "gpt-4o-mini"
    concurrency: int = 10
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


async def _evaluate_relevance(
    session: aiohttp.ClientSession,
    config: RelevanceConfig,
    question: str,
    answer: str,
) -> tuple[bool, str]:
    payload = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": "You are a strict QA evaluator."},
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(question=question, answer=answer),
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
                return bool(data.get("relevant", False)), str(data.get("reason", ""))
        except Exception as exc:
            if attempt == config.retries:
                return False, f"request_failed: {exc}"
            await asyncio.sleep(1.5 * attempt)

    return False, "unknown_error"


async def run_relevance_filter(
    input_path: str,
    output_dir: str,
    config: RelevanceConfig,
    answer_field: str = "expected_result",
) -> None:
    data = load_json(input_path)
    records = flatten_dataset(data)

    keep: list[dict] = []
    remove: list[dict] = []
    semaphore = asyncio.Semaphore(config.concurrency)

    async with aiohttp.ClientSession() as session:

        async def handle_item(item: dict) -> None:
            async with semaphore:
                answer = str(item.get(answer_field) or item.get("expected_result", ""))
                relevant, reason = await _evaluate_relevance(
                    session,
                    config,
                    str(item.get("question", "")),
                    answer,
                )

                out = dict(item)
                if relevant:
                    keep.append(out)
                else:
                    out["reason_removed"] = reason
                    remove.append(out)

        tasks = [handle_item(item) for item in records]
        await tqdm_asyncio.gather(*tasks, total=len(tasks), desc="Relevance filtering")

    save_json(f"{output_dir}/keep.json", keep)
    save_json(f"{output_dir}/remove.json", remove)
