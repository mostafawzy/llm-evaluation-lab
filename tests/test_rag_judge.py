from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import pytest
import respx
from typer.testing import CliRunner

from evallab.cli import app as cli_app
from evallab.judge import calibrate, grade_with_llm, load_human_labels, parse_verdict
from evallab.providers import Message, ProviderError
from evallab.rag import (
    BM25Index,
    OllamaEmbeddingClient,
    OpenAIEmbeddingClient,
    Retriever,
    chunk_corpus,
)
from evallab.runner import Runner, load_config
from evallab.schema import (
    Case,
    ExperimentConfig,
    Generation,
    GenerationOptions,
    HumanLabel,
    OllamaEmbeddingConfig,
    OpenAIEmbeddingConfig,
    RagContext,
)
from evallab.stats import cohens_kappa, recall_at_k, reciprocal_rank
from tests.conftest import ROOT

POLICIES = (ROOT / "data/support/policies.txt").read_text(encoding="utf-8")


class StaticJudgeProvider:
    model = "fake-judge"

    def __init__(self, responses: dict[str, str], fail: bool = False):
        self.responses = responses
        self.fail = fail

    async def generate(self, messages: Sequence[Message], options: GenerationOptions) -> Generation:
        if self.fail:
            raise ProviderError("judge unavailable")
        prompt = messages[-1]["content"].rsplit("Model response:\n", 1)[-1]
        for key, value in self.responses.items():
            if key in prompt:
                return Generation(
                    answer=value, latency_ms=2.0, output_tokens=15, done_reason="stop"
                )
        return Generation(
            answer='{"passed": false, "unsupported_claim": false, "reason": "default fail"}',
            latency_ms=2.0,
            output_tokens=12,
            done_reason="stop",
        )

    async def aclose(self) -> None:
        return None


class FakeEmbeddingClient:
    """Deterministic bag-of-keywords embedding for testing dense & hybrid retrieval."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        vocab = [
            "delivery",
            "shipping",
            "return",
            "refund",
            "warranty",
            "invoice",
            "cairo",
            "water",
        ]
        return [[1.0 if word in t.casefold() else 0.0 for word in vocab] for t in texts]

    async def aclose(self) -> None:
        return None


# --- Stats: Cohen's kappa and retrieval metrics --------------------------------------------


def test_cohens_kappa_values() -> None:
    perfect = cohens_kappa([True, False, True, False], [True, False, True, False])
    assert perfect.kappa == pytest.approx(1.0)
    assert perfect.agreement == pytest.approx(1.0)

    # 8/10 agreement with 1 FP and 1 FN -> p_o = 0.8, p_e = 0.5 -> kappa = 0.6
    moderate = cohens_kappa(
        [True, True, True, True, True, False, False, False, False, False],
        [True, True, True, True, False, True, False, False, False, False],
    )
    assert (moderate.tp, moderate.tn, moderate.fp, moderate.fn) == (4, 4, 1, 1)
    assert moderate.kappa == pytest.approx(0.6)

    assert math.isnan(cohens_kappa([], []).kappa)
    with pytest.raises(ValueError, match="equal length"):
        cohens_kappa([True], [])


def test_recall_and_reciprocal_rank() -> None:
    passages = ["Alpha sentence.", "Standard delivery takes 3–5 business days after dispatch."]
    target = "Standard delivery takes 3–5 business days after dispatch."
    assert recall_at_k(passages, target, k=2)
    assert not recall_at_k(passages, target, k=1)
    assert reciprocal_rank(passages, target) == pytest.approx(0.5)
    assert reciprocal_rank(passages, "missing sentence") == 0.0


# --- RAG chunking & retrievers -------------------------------------------------------------


def test_chunk_corpus_strategies() -> None:
    sentences = chunk_corpus(POLICIES, strategy="sentence")
    assert len(sentences) == 20
    assert sentences[0].section == "Delivery"
    assert "Standard delivery" in sentences[0].text

    paragraphs = chunk_corpus(POLICIES, strategy="paragraph")
    assert len(paragraphs) == 4
    assert [p.section for p in paragraphs] == [
        "Delivery",
        "Returns",
        "Warranty",
        "Billing and support",
    ]

    fixed = chunk_corpus(POLICIES, strategy="fixed", chunk_size=40, chunk_overlap=10)
    assert len(fixed) >= 4


def test_bm25_retrieves_support_policies() -> None:
    chunks = chunk_corpus(POLICIES, strategy="sentence")
    index = BM25Index(chunks)
    top = index.search("How long does express shipping take?", top_k=3)
    texts = [chunks[i].text for i, _ in top]
    assert any("Express delivery takes 1–2 business days" in t for t in texts)


async def test_embedding_and_hybrid_retrievers() -> None:
    for mode in ("embedding", "hybrid"):
        config = RagContext(
            path=ROOT / "data/support/policies.txt",
            retriever=mode,
            top_k=3,
            embedding=OllamaEmbeddingConfig(),
        )
        fake = FakeEmbeddingClient()
        retriever = Retriever(config, POLICIES, embedding_client=fake)
        chunks = await retriever.retrieve("Is accidental water damage covered under warranty?")
        assert len(chunks) == 3
        assert any("water damage" in c.text.casefold() for c in chunks)
        await retriever.aclose()


@respx.mock
async def test_ollama_and_openai_embedding_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    respx.post("http://ollama/api/embed").respond(json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})
    ollama = OllamaEmbeddingClient(OllamaEmbeddingConfig(base_url="http://ollama"))
    assert await ollama.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    await ollama.aclose()

    monkeypatch.setenv("EMB_KEY", "secret")
    respx.post("http://api/v1/embeddings").respond(
        json={
            "data": [
                {"index": 1, "embedding": [0.9, 0.1]},
                {"index": 0, "embedding": [0.1, 0.9]},
            ]
        }
    )
    openai = OpenAIEmbeddingClient(
        OpenAIEmbeddingConfig(base_url="http://api/v1", api_key_env="EMB_KEY")
    )
    assert await openai.embed(["first", "second"]) == [[0.1, 0.9], [0.9, 0.1]]
    await openai.aclose()


def test_rag_config_validation() -> None:
    with pytest.raises(ValueError, match="requires an embedding configuration"):
        RagContext(path=ROOT / "data/support/policies.txt", retriever="hybrid")
    with pytest.raises(ValueError, match="chunk_overlap"):
        RagContext(path=ROOT / "data/support/policies.txt", chunk_size=20, chunk_overlap=20)


# --- LLM-as-judge & calibration ------------------------------------------------------------


def test_parse_verdict_handles_fenced_json_and_errors() -> None:
    raw = '```json\n{"passed": true, "unsupported_claim": false, "reason": "Matches."}\n```'
    verdict = parse_verdict(raw)
    assert verdict.passed is True
    assert verdict.unsupported_claim is False
    with pytest.raises(ValueError, match="JSON object"):
        parse_verdict("I think it passed.")


async def test_grade_with_llm_and_error_handling() -> None:
    case = Case(
        id="c1",
        question="What is the warranty for new devices?",
        expected_behavior="answer",
        reference_answer="12 months from purchase date.",
        reference_evidence="New devices come with a 12-month warranty from the purchase date.",
    )
    ok_json = '{"passed": true, "unsupported_claim": false, "reason": "States 12 months."}'
    judge = StaticJudgeProvider({"12 months": ok_json})
    ok = await grade_with_llm(judge, GenerationOptions(), case, "12 months from purchase.", None)
    assert ok.passed is True
    assert ok.unsupported_claim is False
    assert "12 months" in ok.detail

    failing = StaticJudgeProvider({}, fail=True)
    err = await grade_with_llm(failing, GenerationOptions(), case, "12 months.", None)
    assert err.passed is None
    assert "judge error" in err.detail


async def test_runner_with_rag_and_llm_judge_and_calibration(tmp_path: Path) -> None:
    config = load_config(ROOT / "experiments/support_rag_smoke.yaml")
    config = ExperimentConfig.model_validate(
        {
            **config.model_dump(),
            "graders": ["behavior", "llm_judge"],
            "judge": {"provider": {"kind": "fixture"}},
        }
    )
    pass_json = '{"passed": true, "unsupported_claim": false, "reason": "Correct."}'
    abstain_json = '{"passed": true, "unsupported_claim": true, "reason": "Abstained."}'
    judge = StaticJudgeProvider(
        {
            "3–5 business days": pass_json,
            "1–2 business days": pass_json,
            "do not specify": abstain_json,
        }
    )
    report = await Runner(config, judge_provider=judge).run()
    assert report.summary is not None
    variant = report.summary.variants["structured"]
    assert variant.retrieval is not None
    assert variant.retrieval.top_k == 3
    assert variant.retrieval.total == 20
    assert variant.retrieval.recall_at_k is not None
    assert variant.retrieval.recall_at_k >= 0.85
    assert variant.retrieval.mrr is not None
    assert variant.retrieval.mrr >= 0.8
    assert variant.graders["llm_judge"].passed == 30
    assert variant.graders["llm_judge"].unsupported_claims == 28

    # Calibrate against human labels (all 30 cases)
    labels = [
        HumanLabel(case_id=c.id, passed=(c.id != "support-04"), reason="manual")
        for c in report.cases
    ]
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text("\n".join(label.model_dump_json() for label in labels) + "\n")
    loaded = load_human_labels(labels_path)
    cal = calibrate(report, loaded, grader="llm_judge")
    assert cal.n == 30
    assert len(cal.disagreements) == 1
    assert cal.disagreements[0].case_id == "support-04"


def test_cli_rag_smoke_and_calibrate(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "rag.json"
    res = runner.invoke(
        cli_app, ["run", str(ROOT / "experiments/support_rag_smoke.yaml"), "--output", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "(@3)" in res.output
    assert "MRR" in res.output

    run_id = json.loads(out.read_text())["id"]
    labels_path = tmp_path / "human.jsonl"
    labels_path.write_text(
        "\n".join(
            [
                json.dumps({"case_id": "support-01", "passed": True, "reason": "ok"}),
                json.dumps({"case_id": "support-02", "passed": True, "reason": "ok"}),
                json.dumps({"case_id": "support-03", "passed": False, "reason": "wrong"}),
                json.dumps({"case_id": "support-21", "passed": True, "reason": "abstained"}),
            ]
        )
        + "\n"
    )
    cal = runner.invoke(cli_app, ["calibrate", run_id, str(labels_path), "--grader", "behavior"])
    assert cal.exit_code == 0, cal.output
    payload = json.loads(cal.output)
    assert payload["n"] == 4
    assert payload["kappa"] == 1.0
