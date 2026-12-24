"""Chunking and retrieval (BM25, dense embeddings, and hybrid RRF) for RAG experiments."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from .providers import ProviderError, _post_json
from .schema import (
    EmbeddingConfig,
    OllamaEmbeddingConfig,
    OpenAIEmbeddingConfig,
    RagContext,
    RetrievedChunk,
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


@dataclass(frozen=True)
class Chunk:
    text: str
    section: str | None = None


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold().replace("–", "-"))


def chunk_corpus(
    text: str,
    strategy: str = "sentence",
    chunk_size: int = 120,
    chunk_overlap: int = 20,
) -> list[Chunk]:
    """Split a plain-text corpus into retrieval chunks."""
    if strategy == "sentence":
        chunks: list[Chunk] = []
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            section: str | None = None
            body = lines
            # Treat a short leading line without terminal punctuation as a section heading.
            if len(lines) > 1 and not lines[0].endswith((".", "!", "?", ":")):
                section = lines[0]
                body = lines[1:]
            for line in body:
                chunks.append(Chunk(text=line, section=section))
        return chunks

    if strategy == "paragraph":
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]
        result: list[Chunk] = []
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            section = (
                lines[0] if len(lines) > 1 and not lines[0].endswith((".", "!", "?", ":")) else None
            )
            result.append(Chunk(text=block, section=section))
        return result

    if strategy == "fixed":
        words = text.split()
        if not words:
            return []
        step = max(1, chunk_size - chunk_overlap)
        return [Chunk(text=" ".join(words[i : i + chunk_size])) for i in range(0, len(words), step)]

    raise ValueError(f"Unknown chunk strategy: {strategy!r}")


class BM25Index:
    """Pure-Python Okapi BM25 retriever."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._docs = [
            _tokenize(f"{chunk.section} {chunk.text}" if chunk.section else chunk.text)
            for chunk in self.chunks
        ]
        self._term_freqs = [Counter(doc) for doc in self._docs]
        self._lengths = [len(doc) for doc in self._docs]
        self._avgdl = sum(self._lengths) / len(self._lengths) if self._lengths else 1.0
        doc_freq: Counter[str] = Counter()
        for tf in self._term_freqs:
            for term in tf:
                doc_freq[term] += 1
        n = len(self.chunks)
        self._idf = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1.0) for term, df in doc_freq.items()
        }

    def score_all(self, query: str) -> list[float]:
        terms = _tokenize(query)
        scores: list[float] = []
        for tf, dl in zip(self._term_freqs, self._lengths, strict=True):
            total = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                total += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(total)
        return scores

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = self.score_all(query)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [(i, scores[i]) for i in ranked[:top_k]]


# --- Dense embedding clients ---------------------------------------------------------------


class EmbeddingClient(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def aclose(self) -> None: ...


class OllamaEmbeddingClient:
    def __init__(self, config: OllamaEmbeddingConfig, client: httpx.AsyncClient | None = None):
        self.config = config
        self._client = client or httpx.AsyncClient(timeout=config.timeout_s)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        url = f"{self.config.base_url.rstrip('/')}/api/embed"
        try:
            body, _ = await _post_json(
                self._client, url, {"model": self.config.model, "input": list(texts)}
            )
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"Ollama embed returned HTTP {error.response.status_code}. "
                f"Run 'ollama pull {self.config.model}'."
            ) from error
        except httpx.TransportError as error:
            raise ProviderError(
                f"Could not reach Ollama at {self.config.base_url}: {error}"
            ) from error
        vectors = body.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ProviderError("Unexpected Ollama /api/embed response shape")
        return [[float(x) for x in vec] for vec in vectors]

    async def aclose(self) -> None:
        await self._client.aclose()


class OpenAIEmbeddingClient:
    def __init__(self, config: OpenAIEmbeddingConfig, client: httpx.AsyncClient | None = None):
        self.config = config
        headers: dict[str, str] = {}
        if config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise ProviderError(f"Set the {config.api_key_env} environment variable")
            headers["Authorization"] = f"Bearer {key}"
        self._client = client or httpx.AsyncClient(timeout=config.timeout_s, headers=headers)
        if client is not None:
            self._client.headers.update(headers)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        url = f"{self.config.base_url.rstrip('/')}/embeddings"
        try:
            body, _ = await _post_json(
                self._client, url, {"model": self.config.model, "input": list(texts)}
            )
        except httpx.HTTPStatusError as error:
            raise ProviderError(
                f"{self.config.base_url} embeddings returned HTTP {error.response.status_code}"
            ) from error
        except httpx.TransportError as error:
            raise ProviderError(f"Could not reach {self.config.base_url}: {error}") from error
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ProviderError("Unexpected embeddings response shape")
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        return [[float(x) for x in item["embedding"]] for item in ordered]

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedding_client(config: EmbeddingConfig) -> EmbeddingClient:
    if isinstance(config, OllamaEmbeddingConfig):
        return OllamaEmbeddingClient(config)
    return OpenAIEmbeddingClient(config)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Retriever:
    """Indexes a corpus once and serves top-k chunks per question."""

    def __init__(
        self,
        config: RagContext,
        corpus_text: str,
        embedding_client: EmbeddingClient | None = None,
    ):
        self.config = config
        self.chunks = chunk_corpus(
            corpus_text,
            strategy=config.chunk_strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        if not self.chunks:
            raise ValueError("RAG corpus produced no chunks")
        self._bm25 = BM25Index(self.chunks) if config.retriever in ("bm25", "hybrid") else None
        self._embed_client = embedding_client
        if self._embed_client is None and config.embedding is not None:
            self._embed_client = build_embedding_client(config.embedding)
        self._vectors: list[list[float]] | None = None

    async def _ensure_vectors(self) -> list[list[float]]:
        if self._vectors is None:
            if self._embed_client is None:
                raise ProviderError("Embedding client is not configured")
            texts = [
                f"{chunk.section}: {chunk.text}" if chunk.section else chunk.text
                for chunk in self.chunks
            ]
            self._vectors = await self._embed_client.embed(texts)
        return self._vectors

    async def retrieve(self, query: str) -> list[RetrievedChunk]:
        top_k = min(self.config.top_k, len(self.chunks))
        if self.config.retriever == "bm25":
            assert self._bm25 is not None
            ranked = self._bm25.search(query, top_k)
        elif self.config.retriever == "embedding":
            vectors = await self._ensure_vectors()
            assert self._embed_client is not None
            (q_vec,) = await self._embed_client.embed([query])
            scores = [_cosine(q_vec, vec) for vec in vectors]
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            ranked = [(i, scores[i]) for i in order[:top_k]]
        else:
            # Hybrid Reciprocal Rank Fusion (k = 60).
            assert self._bm25 is not None
            assert self._embed_client is not None
            bm25_order = [i for i, _ in self._bm25.search(query, len(self.chunks))]
            vectors = await self._ensure_vectors()
            (q_vec,) = await self._embed_client.embed([query])
            dense_scores = [_cosine(q_vec, vec) for vec in vectors]
            dense_order = sorted(range(len(dense_scores)), key=lambda i: (-dense_scores[i], i))
            rrf: dict[int, float] = {}
            for rank, idx in enumerate(bm25_order, start=1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
            for rank, idx in enumerate(dense_order, start=1):
                rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
            order = sorted(rrf, key=lambda i: (-rrf[i], i))
            ranked = [(i, rrf[i]) for i in order[:top_k]]

        return [
            RetrievedChunk(
                text=self.chunks[idx].text,
                score=round(score, 4),
                rank=rank,
                section=self.chunks[idx].section,
            )
            for rank, (idx, score) in enumerate(ranked, start=1)
        ]

    async def aclose(self) -> None:
        if self._embed_client is not None:
            await self._embed_client.aclose()
