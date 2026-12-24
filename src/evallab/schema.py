"""Typed data model shared by datasets, experiment configs, runners, and reports."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExpectedBehavior(StrEnum):
    ANSWER = "answer"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str = Field(min_length=1)
    source_url: str | None = None
    revision: str | None = None


class Case(BaseModel):
    """One labeled evaluation case.

    ``evidence`` is the passage set supplied to the model for evidence-scoped experiments.
    ``reference_evidence`` is the sentence in a corpus that supports the reference answer
    (``None`` for abstention cases); it doubles as the retrieval target for RAG experiments.
    """

    model_config = ConfigDict(extra="allow")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_behavior: ExpectedBehavior
    reference_answer: str
    evidence: list[Evidence] = Field(default_factory=list)
    reference_evidence: str | None = None

    @model_validator(mode="after")
    def _check_reference_evidence(self) -> Case:
        if self.expected_behavior is ExpectedBehavior.ABSTAIN and self.reference_evidence:
            raise ValueError(f"{self.id}: abstention cases must not have reference_evidence")
        return self


class Dataset(BaseModel):
    name: str
    sha256: str
    cases: list[Case]

    @classmethod
    def load(cls, path: Path) -> Dataset:
        raw = path.read_bytes()
        cases: list[Case] = []
        for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                cases.append(Case.model_validate(json.loads(line)))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
        if not cases:
            raise ValueError(f"{path}: dataset is empty")
        ids = [case.id for case in cases]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: case IDs must be unique")
        return cls(name=path.name, sha256=sha256_bytes(raw), cases=cases)


# --- Experiment configuration -------------------------------------------------------------


class OllamaProviderConfig(BaseModel):
    kind: Literal["ollama"] = "ollama"
    model: str
    base_url: str = "http://127.0.0.1:11434"
    think: bool = False
    timeout_s: float = 180


class OpenAIProviderConfig(BaseModel):
    """Any OpenAI-compatible chat completions API (OpenAI, Gemini, Groq, vLLM, LM Studio...)."""

    kind: Literal["openai"] = "openai"
    model: str
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str | None = "OPENAI_API_KEY"
    timeout_s: float = 180


class FixtureProviderConfig(BaseModel):
    """Deterministic responses keyed by question, used for integration tests."""

    kind: Literal["fixture"] = "fixture"
    model: str = "fixture"
    responses: dict[str, str] = Field(default_factory=dict)
    default: str = "INSUFFICIENT_EVIDENCE"


ProviderConfig = Annotated[
    OllamaProviderConfig | OpenAIProviderConfig | FixtureProviderConfig,
    Field(discriminator="kind"),
]


class OllamaEmbeddingConfig(BaseModel):
    kind: Literal["ollama"] = "ollama"
    model: str = "nomic-embed-text"
    base_url: str = "http://127.0.0.1:11434"
    timeout_s: float = 60


class OpenAIEmbeddingConfig(BaseModel):
    kind: Literal["openai"] = "openai"
    model: str = "text-embedding-3-small"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str | None = "OPENAI_API_KEY"
    timeout_s: float = 60


EmbeddingConfig = Annotated[
    OllamaEmbeddingConfig | OpenAIEmbeddingConfig, Field(discriminator="kind")
]


class CaseEvidenceContext(BaseModel):
    """Supply each case's own ``evidence`` passages."""

    strategy: Literal["case_evidence"] = "case_evidence"


class CorpusContext(BaseModel):
    """Supply an entire corpus file (full-context prompting)."""

    strategy: Literal["corpus"] = "corpus"
    path: Path


class RagContext(BaseModel):
    """Retrieve top-k passages from a corpus file using BM25, embeddings, or hybrid RRF."""

    strategy: Literal["rag"] = "rag"
    path: Path
    retriever: Literal["bm25", "embedding", "hybrid"] = "bm25"
    top_k: int = Field(default=3, ge=1, le=50)
    chunk_strategy: Literal["sentence", "paragraph", "fixed"] = "sentence"
    chunk_size: int = Field(default=120, ge=10, le=2000)
    chunk_overlap: int = Field(default=20, ge=0, le=500)
    embedding: EmbeddingConfig | None = None

    @model_validator(mode="after")
    def _check_rag_options(self) -> RagContext:
        if self.retriever in ("embedding", "hybrid") and self.embedding is None:
            raise ValueError(f"retriever={self.retriever!r} requires an embedding configuration")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class NoContext(BaseModel):
    strategy: Literal["none"] = "none"


ContextConfig = Annotated[
    CaseEvidenceContext | CorpusContext | RagContext | NoContext, Field(discriminator="strategy")
]

GraderName = Literal["exact_match", "behavior", "reference_overlap", "llm_judge"]


class GenerationOptions(BaseModel):
    temperature: float = 0
    seed: int | None = 42
    max_tokens: int = 192
    num_ctx: int | None = None  # Ollama only


class JudgeConfig(BaseModel):
    """Provider and options used by the ``llm_judge`` grader."""

    provider: ProviderConfig
    options: GenerationOptions = Field(
        default_factory=lambda: GenerationOptions(temperature=0, seed=42, max_tokens=256)
    )


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    description: str = ""
    dataset: Path
    context: ContextConfig = Field(default_factory=CaseEvidenceContext)
    provider: ProviderConfig
    options: GenerationOptions = Field(default_factory=GenerationOptions)
    prompts: dict[str, str] = Field(min_length=1)
    graders: list[GraderName] = Field(default_factory=lambda: list[GraderName](["behavior"]))
    judge: JudgeConfig | None = None
    concurrency: int = Field(default=1, ge=1, le=64)
    alternate_order: bool = True
    cache: bool = False

    @model_validator(mode="after")
    def _check_judge(self) -> ExperimentConfig:
        if "llm_judge" in self.graders and self.judge is None:
            raise ValueError("graders includes 'llm_judge' but no judge configuration was provided")
        return self

    def resolve_paths(self, base: Path) -> ExperimentConfig:
        """Make dataset/corpus paths absolute relative to ``base`` (the project root)."""
        updates: dict[str, Any] = {}
        if not self.dataset.is_absolute():
            updates["dataset"] = (base / self.dataset).resolve()
        if (
            isinstance(self.context, CorpusContext | RagContext)
            and not self.context.path.is_absolute()
        ):
            updates["context"] = self.context.model_copy(
                update={"path": (base / self.context.path).resolve()}
            )
        return self.model_copy(update=updates)


# --- Results -------------------------------------------------------------------------------


class Generation(BaseModel):
    answer: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    model_load_ms: float | None = None
    done_reason: str | None = None
    cached: bool = False


class RetrievedChunk(BaseModel):
    text: str
    score: float
    rank: int
    section: str | None = None


class Grade(BaseModel):
    grader: str
    passed: bool | None
    score: float | None = None
    detail: str = ""
    unsupported_claim: bool | None = None


class CaseResult(BaseModel):
    case_id: str
    variant: str
    position: int
    generation: Generation | None
    error: str | None = None
    grades: list[Grade] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)


class HumanLabel(BaseModel):
    """Manual rubric decision for one case, used to calibrate ``llm_judge``."""

    case_id: str = Field(min_length=1)
    passed: bool
    unsupported_claim: bool = False
    reason: str = ""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
