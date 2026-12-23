"""FastAPI application serving experiments and runs to the dashboard."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel

from .report import RunReport, Summary
from .runner import Runner, load_config
from .schema import ExperimentConfig
from .storage import Store

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ExperimentInfo(BaseModel):
    file: str
    name: str
    description: str
    provider: str
    model: str
    dataset: str
    variants: list[str]
    graders: list[str]


class RunListItem(BaseModel):
    id: str
    name: str
    model: str
    provider: str
    dataset: str
    status: str
    source: str
    created_at: datetime
    progress: tuple[int, int] | None = None
    summary: Summary | None = None


class StartRun(BaseModel):
    experiment: str


class SmokeCase(BaseModel):
    id: str
    question: str
    expected: str
    actual: str
    correct: bool
    latency_ms: float


class SmokeResult(BaseModel):
    mode: Literal["fixture"] = "fixture"
    run_id: str
    dataset: str
    case_count: int
    exact_match: float
    cases: list[SmokeCase]


def _experiments_dir() -> Path:
    return Path(os.environ.get("EVALLAB_EXPERIMENTS_DIR", PROJECT_ROOT / "experiments"))


def create_app(store: Store | None = None, experiments_dir: Path | None = None) -> FastAPI:
    tasks: set[asyncio.Task[Any]] = set()
    progress: dict[str, tuple[int, int]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store or Store()
        app.state.experiments_dir = experiments_dir or _experiments_dir()
        yield
        for task in tasks:
            task.cancel()

    app = FastAPI(title="LLM Evaluation Lab", version="0.2.0", lifespan=lifespan)

    def get_store(request: Request) -> Store:
        result: Store = request.app.state.store
        return result

    def load_experiment(request: Request, name: str) -> ExperimentConfig:
        directory: Path = request.app.state.experiments_dir
        for path in sorted(directory.glob("*.yaml")):
            config = load_config(path)
            if name in (config.name, path.stem):
                return config
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No experiment named {name!r}")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/experiments")
    def list_experiments(request: Request) -> list[ExperimentInfo]:
        directory: Path = request.app.state.experiments_dir
        items = []
        for path in sorted(directory.glob("*.yaml")):
            config = load_config(path)
            items.append(
                ExperimentInfo(
                    file=path.name,
                    name=config.name,
                    description=config.description,
                    provider=config.provider.kind,
                    model=config.provider.model,
                    dataset=config.dataset.name,
                    variants=list(config.prompts),
                    graders=list(config.graders),
                )
            )
        return items

    @app.get("/api/runs")
    def list_runs(request: Request, limit: int = 100) -> list[RunListItem]:
        store = get_store(request)
        items = []
        for row in store.list(limit):
            report = RunReport.model_validate_json(row.report_json)
            items.append(
                RunListItem(
                    id=row.id,
                    name=row.name,
                    model=row.model,
                    provider=row.provider,
                    dataset=row.dataset,
                    status=row.status,
                    source=row.source,
                    created_at=row.created_at,
                    progress=progress.get(row.id),
                    summary=report.summary,
                )
            )
        return items

    @app.get("/api/runs/{run_id}")
    def get_run(request: Request, run_id: str) -> RunReport:
        report = get_store(request).get(run_id)
        if report is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        return report

    @app.delete("/api/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_run(request: Request, run_id: str) -> None:
        if not get_store(request).delete(run_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")

    @app.post("/api/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_run(request: Request, body: StartRun) -> RunListItem:
        store = get_store(request)
        config = load_experiment(request, body.experiment)
        try:
            runner = Runner(config)
            report, _ = runner.prepare()
        except (OSError, ValueError, RuntimeError) as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error
        store.save(report)
        total = len(report.cases) * len(config.prompts)
        progress[report.id] = (0, total)

        def on_result(_: object) -> None:
            done, total_ = progress[report.id]
            progress[report.id] = (done + 1, total_)

        async def execute() -> None:
            try:
                await runner.run(report, on_result=on_result)
            except Exception:  # status and error are recorded on the report
                pass
            finally:
                store.save(report)
                progress.pop(report.id, None)

        task = asyncio.create_task(execute())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return RunListItem(
            id=report.id,
            name=report.name,
            model=report.model,
            provider=report.provider,
            dataset=report.dataset,
            status=report.status,
            source=report.source,
            created_at=report.created_at,
            progress=progress.get(report.id),
        )

    @app.post("/api/experiments/smoke")
    async def run_smoke(request: Request) -> SmokeResult:
        """Run the fixture smoke experiment synchronously (kept for the original dashboard)."""
        store = get_store(request)
        config = load_experiment(request, "smoke")
        report = await Runner(config).run()
        store.save(report)
        by_id = {case.id: case for case in report.cases}
        cases = []
        for result in report.results:
            case = by_id[result.case_id]
            correct = any(g.grader == "exact_match" and g.passed for g in result.grades)
            cases.append(
                SmokeCase(
                    id=case.id,
                    question=case.question,
                    expected=case.reference_answer,
                    actual=result.generation.answer if result.generation else "",
                    correct=correct,
                    latency_ms=result.generation.latency_ms if result.generation else 0,
                )
            )
        return SmokeResult(
            run_id=report.id,
            dataset=Path(report.dataset).stem,
            case_count=len(cases),
            exact_match=sum(c.correct for c in cases) / len(cases),
            cases=cases,
        )

    return app


app = create_app()
