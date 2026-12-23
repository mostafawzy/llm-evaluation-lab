"""Config-driven experiment runner."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import yaml

from .graders import grade
from .providers import Message, Provider, ProviderError, build_provider
from .report import RunReport, summarize
from .schema import (
    Case,
    CaseEvidenceContext,
    CaseResult,
    CorpusContext,
    Dataset,
    ExpectedBehavior,
    ExperimentConfig,
    Generation,
    sha256_bytes,
)

ResultCallback = Callable[[CaseResult], None]
DEFAULT_CACHE_DIR = Path(".cache/evallab")


def load_config(path: Path) -> ExperimentConfig:
    """Load a YAML experiment. Relative paths inside it resolve against the YAML file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return ExperimentConfig.model_validate(data).resolve_paths(path.resolve().parent)


def build_messages(instruction: str, case: Case, context: str | None) -> list[Message]:
    user = f"Question: {case.question}"
    if context is not None:
        user = f"Documentation:\n{context}\n\n{user}"
    return [{"role": "system", "content": instruction}, {"role": "user", "content": user}]


class _Cache:
    def __init__(self, directory: Path):
        self.directory = directory

    def key(self, config: ExperimentConfig, messages: list[Message]) -> str:
        identity = {
            "provider": config.provider.model_dump(exclude={"responses", "timeout_s"}),
            "options": config.options.model_dump(),
            "messages": messages,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> Generation | None:
        path = self.directory / f"{key}.json"
        if not path.exists():
            return None
        return Generation.model_validate_json(path.read_text()).model_copy(update={"cached": True})

    def put(self, key: str, generation: Generation) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / f"{key}.json").write_text(generation.model_dump_json())


class Runner:
    def __init__(
        self,
        config: ExperimentConfig,
        provider: Provider | None = None,
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ):
        self.config = config
        self.provider = provider or build_provider(config.provider)
        self.cache = _Cache(cache_dir) if config.cache else None

    def prepare(self) -> tuple[RunReport, str | None]:
        config = self.config
        dataset = Dataset.load(config.dataset)
        corpus_text: str | None = None
        corpus_name = corpus_sha = None
        if isinstance(config.context, CorpusContext):
            raw = config.context.path.read_bytes()
            corpus_text = raw.decode("utf-8")
            corpus_name, corpus_sha = config.context.path.name, sha256_bytes(raw)
            for case in dataset.cases:
                if case.expected_behavior is ExpectedBehavior.ANSWER and (
                    not case.reference_evidence or case.reference_evidence not in corpus_text
                ):
                    raise ValueError(f"{case.id}: reference_evidence not found in the corpus")
        elif isinstance(config.context, CaseEvidenceContext):
            missing = [case.id for case in dataset.cases if not case.evidence]
            if missing:
                raise ValueError(f"Cases without evidence: {', '.join(missing)}")
        report = RunReport(
            name=config.name,
            description=config.description,
            model=self.provider.model,
            provider=config.provider.kind,
            dataset=dataset.name,
            dataset_sha256=dataset.sha256,
            corpus=corpus_name,
            corpus_sha256=corpus_sha,
            config=config.model_dump(mode="json", exclude={"provider": {"responses"}}),
            cases=dataset.cases,
        )
        return report, corpus_text

    def _context_for(self, case: Case, corpus_text: str | None) -> str | None:
        if isinstance(self.config.context, CorpusContext):
            return corpus_text
        if isinstance(self.config.context, CaseEvidenceContext):
            return "\n\n".join(passage.text for passage in case.evidence)
        return None

    async def _generate(self, messages: list[Message]) -> Generation:
        key = self.cache.key(self.config, messages) if self.cache else None
        if self.cache and key and (hit := self.cache.get(key)):
            return hit
        generation = await self.provider.generate(messages, self.config.options)
        if self.cache and key:
            self.cache.put(key, generation)
        return generation

    async def _run_case(self, index: int, case: Case, corpus_text: str | None) -> list[CaseResult]:
        variants = list(self.config.prompts)
        if self.config.alternate_order and index % 2 == 1:
            # Alternate order to reduce systematic first-call effects.
            variants.reverse()
        context = self._context_for(case, corpus_text)
        results = []
        for position, variant in enumerate(variants):
            messages = build_messages(self.config.prompts[variant], case, context)
            try:
                generation = await self._generate(messages)
            except ProviderError as error:
                results.append(
                    CaseResult(
                        case_id=case.id,
                        variant=variant,
                        position=position,
                        generation=None,
                        error=str(error),
                    )
                )
                continue
            results.append(
                CaseResult(
                    case_id=case.id,
                    variant=variant,
                    position=position,
                    generation=generation,
                    grades=grade(case, generation.answer, self.config.graders),
                )
            )
        return results

    async def run(
        self, report: RunReport | None = None, on_result: ResultCallback | None = None
    ) -> RunReport:
        """Run all cases. Pass a report from ``prepare()`` to persist it before running."""
        prepared, corpus_text = self.prepare()
        report = report or prepared
        semaphore = asyncio.Semaphore(self.config.concurrency)

        async def worker(index: int, case: Case) -> list[CaseResult]:
            async with semaphore:
                results = await self._run_case(index, case, corpus_text)
            for result in results:
                if on_result:
                    on_result(result)
            return results

        try:
            batches = await asyncio.gather(
                *(worker(i, case) for i, case in enumerate(report.cases))
            )
            report.results = [result for batch in batches for result in batch]
            report.summary = summarize(report)
            report.status = "completed"
        except Exception as error:
            report.status = "failed"
            report.error = str(error)
            raise
        finally:
            await self.provider.aclose()
        return report


async def run_experiment(
    config: ExperimentConfig, provider: Provider | None = None, cache_dir: Path = DEFAULT_CACHE_DIR
) -> RunReport:
    return await Runner(config, provider, cache_dir).run()
