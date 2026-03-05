from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass

from fastembed.sparse import SparseTextEmbedding
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import PointStruct
from tqdm import tqdm
from underthesea import word_tokenize


@dataclass
class UpsertConfig:
    dataset_path: str
    dense_model_path: str
    collection_name: str = "qa_bank_collection_backup"
    qdrant_url: str = "http://100.65.71.50:6333/"
    batch_size: int = 200
    dense_dim: int = 1024
    timeout_sec: int = 120


def normalize_vi(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_vi(text: str) -> str:
    return word_tokenize(normalize_vi(text), format="text")


def normalize_text(text: str) -> str:
    if not text:
        return ""
    return text.lower().strip()


def init_qdrant(config: UpsertConfig) -> QdrantClient:
    api_key = os.getenv("QDRANT_API_KEY")
    url = os.getenv("QDRANT_URL", config.qdrant_url).rstrip("/")
    return QdrantClient(url=url, api_key=api_key, timeout=config.timeout_sec)


def wait_for_qdrant(client: QdrantClient, retries: int = 5, delay: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            client.get_collections()
            return
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Cannot reach Qdrant after {retries} retries: {exc}") from exc
            time.sleep(delay)


def upsert_with_retry(
    client: QdrantClient,
    collection_name: str,
    points: list[PointStruct],
    retries: int = 3,
    delay: int = 2,
) -> None:
    for attempt in range(1, retries + 1):
        try:
            client.upsert(collection_name=collection_name, points=points)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(delay)


def init_models(dense_model_path: str):
    sparse = SparseTextEmbedding(model_name="Qdrant/bm25")
    dense = HuggingFaceEmbeddings(
        model_name=dense_model_path,
        model_kwargs={"local_files_only": True, "trust_remote_code": True},
    )
    return dense, sparse


def embed_text(text: str, dense_model, sparse_model):
    dense_vec = dense_model.embed_query(text)
    sparse_text = tokenize_vi(text)
    sparse_embedding = list(sparse_model.embed([sparse_text]))[0]
    sparse_vec = models.SparseVector(
        indices=sparse_embedding.indices.tolist(),
        values=sparse_embedding.values.tolist(),
    )
    return dense_vec, sparse_vec


def create_collection_if_not_exist(client: QdrantClient, config: UpsertConfig) -> None:
    try:
        client.get_collection(config.collection_name)
        return
    except Exception:
        pass

    client.create_collection(
        collection_name=config.collection_name,
        vectors_config={
            "dense": models.VectorParams(size=config.dense_dim, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True)
            ),
        },
        on_disk_payload=True,
        shard_number=1,
    )


def _parse_class_id(class_name: str) -> int:
    try:
        return int(str(class_name).split("_")[1])
    except Exception:
        return -1


def run_upsert(config: UpsertConfig) -> None:
    with open(config.dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    client = init_qdrant(config)
    wait_for_qdrant(client)
    create_collection_if_not_exist(client, config)
    dense_model, sparse_model = init_models(config.dense_model_path)

    total_items = 0
    for subject_data in data.values():
        if not isinstance(subject_data, dict):
            continue
        for items in subject_data.values():
            if isinstance(items, list):
                total_items += len(items)

    points: list[PointStruct] = []
    upserted = 0

    pbar = tqdm(total=total_items, desc="Upserting QA items", unit="item")

    for subject, classes in data.items():
        if not isinstance(classes, dict):
            continue

        for class_name, items in classes.items():
            if not isinstance(items, list):
                continue

            class_id = _parse_class_id(class_name)
            for item in items:
                question = item.get("question", "")
                answer = item.get("expected_result", "")
                question_norm = normalize_text(question)
                answer_norm = normalize_text(answer)
                item_type = item.get("type", "unknown")
                lesson = item.get("lesson", "unknown")

                context = f"Question: {question_norm}\nAnswer: {answer_norm}"
                q_dense, q_sparse = embed_text(question_norm, dense_model, sparse_model)

                points.append(
                    PointStruct(
                        id=str(uuid.uuid4()),
                        payload={
                            "metadata": {
                                "kb_id": class_id,
                                "lesson": lesson,
                                "subject": subject,
                                "question": question,
                                "answer": answer,
                                "types": item_type,
                            },
                            "page_content": context,
                        },
                        vector={
                            "dense": q_dense,
                            "sparse": q_sparse,
                        },
                    )
                )

                pbar.update(1)

                if len(points) >= config.batch_size:
                    upsert_with_retry(client, config.collection_name, points)
                    upserted += len(points)
                    points = []

    if points:
        upsert_with_retry(client, config.collection_name, points)
        upserted += len(points)

    pbar.close()
    print(f"Upsert completed. Total points: {upserted}")
