import json
import re
import time
from pathlib import Path
from typing import Any

import litellm
from pydantic import ValidationError
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.schemas import QAWithCitations

SYSTEM_PROMPT = """You are a strict evidence-grounded research assistant.
Answer the user's question using ONLY the provided context chunks.
- Cite every chunk ID you rely on in `cited_chunk_ids`.
- If the provided context does not contain enough information to answer the question, set `abstained` to true, leave `cited_chunk_ids` empty, and explain why in `abstention_reason`.
- Do NOT invent facts outside the provided context.
"""


def extract_json_object(raw_text: str) -> str:
    """Extract a JSON object from raw LLM output, stripping markdown fences or surrounding prose."""
    text = (raw_text or "").strip()
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1]
    return text


def _resolve_model_path(model_path: str, hf_fallback: str) -> str:
    """Return local model path if weights exist; otherwise fall back to Hugging Face ID for local paths."""
    local_dir = Path(model_path)
    has_weights = (local_dir / "model.safetensors").is_file() or (local_dir / "pytorch_model.bin").is_file()
    if has_weights:
        return model_path
    is_local_path = (
        local_dir.exists()
        or model_path.startswith(("models/", "models\\", "./", ".\\", "/"))
        or local_dir.is_absolute()
    )
    return hf_fallback if is_local_path else model_path


class RAGPipeline:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.qdrant_path = config.get("qdrant_path", "data/processed/qdrant_db")
        self.collection_name = config.get("collection_name", "rag_corpus")
        self.chunks_path = Path(config.get("chunks_path", "data/processed/chunks.jsonl"))

        retrieval_cfg = config["retrieval"]
        self.mode = retrieval_cfg.get("mode", "dense")  # "dense" | "hybrid"
        self.top_k = retrieval_cfg.get("top_k", 5)
        self.use_reranker = retrieval_cfg.get("use_reranker", False)

        # Load embedding model & Qdrant client (fall back to HF Hub ID if local weights are missing)
        embed_model_path = _resolve_model_path(
            retrieval_cfg.get("embedding_model", "models/bge-small-en-v1.5"),
            "BAAI/bge-small-en-v1.5",
        )
        self.encoder = SentenceTransformer(embed_model_path)
        self.qdrant = QdrantClient(path=self.qdrant_path)

        # Load chunks for BM25 hybrid search and Qdrant auto-initialization
        self.chunks: list[dict[str, str]] = []
        if self.chunks_path.exists():
            with self.chunks_path.open("r", encoding="utf-8") as f:
                self.chunks = [json.loads(line) for line in f if line.strip()]

        if not self.qdrant.collection_exists(self.collection_name) and self.chunks:
            from qdrant_client.models import Distance, PointStruct, VectorParams

            vectors = self.encoder.encode(
                [c["text"] for c in self.chunks],
                show_progress_bar=False,
            )
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
            )
            points = [
                PointStruct(id=idx, vector=vec.tolist(), payload=chunk)
                for idx, (chunk, vec) in enumerate(zip(self.chunks, vectors))
            ]
            self.qdrant.upsert(collection_name=self.collection_name, points=points)
            print(
                f"[RAGPipeline] Created and populated collection '{self.collection_name}' with {len(self.chunks)} chunks."
            )

        self.bm25 = (
            BM25Okapi([c["text"].lower().split() for c in self.chunks])
            if self.chunks and self.mode == "hybrid"
            else None
        )

        # Optional reranker (loaded only when enabled in YAML)
        reranker_model_path = _resolve_model_path(
            retrieval_cfg.get("reranker_model", "BAAI/bge-reranker-base"),
            "BAAI/bge-reranker-base",
        )
        self.reranker = (
            CrossEncoder(reranker_model_path)
            if self.use_reranker
            else None
        )

        gen_cfg = config["generation"]
        self.model = gen_cfg["model"]
        self.temperature = gen_cfg.get("temperature", 0.0)

    def retrieve(self, query: str) -> list[dict[str, str]]:
        query_vec = self.encoder.encode(query).tolist()
        candidate_k = self.top_k * 3 if self.use_reranker else self.top_k

        # 1. Dense search (Qdrant)
        dense_hits = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=candidate_k,
        ).points
        results = [
            {
                "chunk_id": hit.payload["chunk_id"],
                "doc_id": hit.payload["doc_id"],
                "text": hit.payload["text"],
            }
            for hit in dense_hits
        ]

        # 2. Optional BM25 hybrid merge (simple dedup)
        if self.mode == "hybrid" and self.bm25 is not None:
            tokenized = query.lower().split()
            scores = self.bm25.get_scores(tokenized)
            top_bm25_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:candidate_k]
            seen_ids = {r["chunk_id"] for r in results}
            for idx in top_bm25_idx:
                c = self.chunks[idx]
                if c["chunk_id"] not in seen_ids:
                    results.append(c)
                    seen_ids.add(c["chunk_id"])

        # 3. Optional Cross-Encoder reranking
        if self.reranker is not None and results:
            pairs = [(query, r["text"]) for r in results]
            rerank_scores = self.reranker.predict(pairs)
            ranked = sorted(zip(results, rerank_scores), key=lambda x: x[1], reverse=True)
            results = [r for r, _ in ranked]

        return results[: self.top_k]

    def generate(self, question: str, contexts: list[dict[str, str]]) -> dict[str, Any]:
        context_block = "\n\n".join(
            f"[CHUNK_ID: {c['chunk_id']}]\n{c['text']}" for c in contexts
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"

        start = time.perf_counter()
        max_retries = 5
        use_response_format = "qwen" not in self.model.lower()
        response = None
        attempt = 0
        while attempt < max_retries:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.temperature,
            }
            if use_response_format:
                kwargs["response_format"] = QAWithCitations
            try:
                response = litellm.completion(**kwargs)
                break
            except litellm.RateLimitError as e:
                err_msg = str(e)
                if "requests per day" in err_msg.lower() or "RPD" in err_msg:
                    raise
                wait_s = 6 * (attempt + 1)
                attempt += 1
                if attempt >= max_retries:
                    print(f"[generate] RateLimitError persisted after {max_retries} attempts: {e}")
                    break
                print(f"[generate] RateLimitError (attempt {attempt}/{max_retries}); retrying in {wait_s}s...")
                time.sleep(wait_s)
            except (litellm.InternalServerError, litellm.APIConnectionError, litellm.Timeout) as e:
                wait_s = 4 * (attempt + 1)
                attempt += 1
                if attempt >= max_retries:
                    print(f"[generate] {type(e).__name__} persisted after {max_retries} attempts: {e}")
                    break
                print(f"[generate] {type(e).__name__} (attempt {attempt}/{max_retries}); retrying in {wait_s}s...")
                time.sleep(wait_s)
            except litellm.BadRequestError as e:
                if use_response_format:
                    print(f"[generate] BadRequestError with response_format; retrying without response_format: {e}")
                    use_response_format = False
                    continue
                print(f"[generate] BadRequestError persisted without response_format: {e}")
                break

        latency_ms = (time.perf_counter() - start) * 1000.0

        if response is None:
            return {
                "parsed": QAWithCitations(
                    answer="",
                    cited_chunk_ids=[],
                    abstained=False,
                    abstention_reason="GENERATION_FAILED",
                ),
                "raw_content": "",
                "format_ok": False,
                "latency_ms": round(latency_ms, 2),
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }

        raw_content = response.choices[0].message.content
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        format_ok = True
        try:
            cleaned_json = extract_json_object(raw_content)
            parsed = QAWithCitations.model_validate_json(cleaned_json)
        except ValidationError:
            format_ok = False
            parsed = QAWithCitations(
                answer=raw_content or "",
                cited_chunk_ids=[],
                abstained=False,
                abstention_reason="FORMAT_VALIDATION_FAILED",
            )

        return {
            "parsed": parsed,
            "raw_content": raw_content,
            "format_ok": format_ok,
            "latency_ms": round(latency_ms, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def run(self, question: str) -> dict[str, Any]:
        retrieved = self.retrieve(question)
        gen_result = self.generate(question, retrieved)
        return {
            "question": question,
            "retrieved_chunks": retrieved,
            "retrieved_chunk_ids": [c["chunk_id"] for c in retrieved],
            **gen_result,
        }