"""FastAPI application serving experiments, runs, comparison, human review, and SSE progress."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .judge import CalibrationReport, calibrate
from .report import RunReport, Summary
from .runner import Runner, load_config
from .schema import ExperimentConfig, HumanLabel
from .stats import mcnemar_exact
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


class LabelPayload(BaseModel):
    variant: str
    case_id: str
    passed: bool
    unsupported_claim: bool = False
    reason: str = ""


class LabelItem(LabelPayload):
    run_id: str
    updated_at: datetime


class ComparedCase(BaseModel):
    case_id: str
    question: str
    expected_behavior: str
    reference_answer: str
    answer_a: str | None
    answer_b: str | None
    passed_a: bool | None
    passed_b: bool | None
    changed: bool


class RunComparison(BaseModel):
    run_a: str
    run_b: str
    name_a: str
    name_b: str
    variant_a: str
    variant_b: str
    grader: str
    shared_cases: int
    a_passed: int
    b_passed: int
    a_only: int
    b_only: int
    both: int
    neither: int
    p_value: float
    cases: list[ComparedCase]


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


def _pick_variant(report: RunReport, requested: str | None, label: str) -> str:
    variants = sorted({r.variant for r in report.results})
    if requested is not None:
        if requested not in variants:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                f"Run {report.id} has no variant {requested!r} (available: {variants})",
            )
        return requested
    if not variants:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Run {report.id} has no results")
    if len(variants) > 1:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            f"Run {report.id} has variants {variants}; pass {label}",
        )
    return variants[0]


def create_app(store: Store | None = None, experiments_dir: Path | None = None) -> FastAPI:
    tasks: set[asyncio.Task[Any]] = set()
    progress: dict[str, tuple[int, int]] = {}
    subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}

    def publish(run_id: str, event: dict[str, Any]) -> None:
        for queue in subscribers.get(run_id, ()):
            queue.put_nowait(event)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store or Store()
        app.state.experiments_dir = experiments_dir or _experiments_dir()
        yield
        for task in tasks:
            task.cancel()

    app = FastAPI(title="LLM Evaluation Lab", version="0.3.0", lifespan=lifespan)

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

    @app.get("/api/runs/{run_id}/events")
    async def run_events(request: Request, run_id: str) -> StreamingResponse:
        """Stream live progress and completion events for a run as Server-Sent Events."""
        report = get_store(request).get(run_id)
        if report is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")

        async def stream() -> AsyncIterator[str]:
            if report.status != "running" and run_id not in progress:
                payload = json.dumps({"type": "done", "status": report.status})
                yield f"data: {payload}\n\n"
                return
            queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            subscribers.setdefault(run_id, []).append(queue)
            try:
                if current := progress.get(run_id):
                    init = json.dumps({"type": "progress", "done": current[0], "total": current[1]})
                    yield f"data: {init}\n\n"
                while True:
                    event = await queue.get()
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("type") == "done":
                        break
            finally:
                queues = subscribers.get(run_id, [])
                if queue in queues:
                    queues.remove(queue)
                if not queues:
                    subscribers.pop(run_id, None)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/api/runs/{run_id}/labels")
    def list_labels(request: Request, run_id: str, variant: str | None = None) -> list[LabelItem]:
        store = get_store(request)
        if store.get(run_id) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        return [
            LabelItem(
                run_id=row.run_id,
                variant=row.variant,
                case_id=row.case_id,
                passed=row.passed,
                unsupported_claim=row.unsupported_claim,
                reason=row.reason,
                updated_at=row.updated_at,
            )
            for row in store.list_labels(run_id, variant=variant)
        ]

    @app.put("/api/runs/{run_id}/labels")
    def save_label(request: Request, run_id: str, body: LabelPayload) -> LabelItem:
        store = get_store(request)
        if store.get(run_id) is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        row = store.save_label(
            run_id=run_id,
            variant=body.variant,
            case_id=body.case_id,
            passed=body.passed,
            unsupported_claim=body.unsupported_claim,
            reason=body.reason,
        )
        return LabelItem(
            run_id=row.run_id,
            variant=row.variant,
            case_id=row.case_id,
            passed=row.passed,
            unsupported_claim=row.unsupported_claim,
            reason=row.reason,
            updated_at=row.updated_at,
        )

    @app.get("/api/runs/{run_id}/calibration")
    def get_calibration(
        request: Request,
        run_id: str,
        grader: str = "behavior",
        variant: str | None = None,
    ) -> CalibrationReport:
        store = get_store(request)
        report = store.get(run_id)
        if report is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
        chosen = _pick_variant(report, variant, "variant")
        rows = store.list_labels(run_id, variant=chosen)
        labels = [
            HumanLabel(
                case_id=row.case_id,
                passed=row.passed,
                unsupported_claim=row.unsupported_claim,
                reason=row.reason,
            )
            for row in rows
        ]
        try:
            return calibrate(report, labels, grader=grader, variant=chosen)
        except ValueError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error

    @app.get("/api/compare")
    def compare_runs(
        request: Request,
        run_a: str,
        run_b: str,
        grader: str = "behavior",
        variant_a: str | None = None,
        variant_b: str | None = None,
    ) -> RunComparison:
        store = get_store(request)
        a, b = store.get(run_a), store.get(run_b)
        if a is None or b is None:
            missing = run_a if a is None else run_b
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {missing!r} not found")
        va = _pick_variant(a, variant_a, "variant_a")
        vb = _pick_variant(b, variant_b, "variant_b")

        res_a = {r.case_id: r for r in a.results if r.variant == va}
        res_b = {r.case_id: r for r in b.results if r.variant == vb}
        cases_a = {c.id: c for c in a.cases}
        shared_ids = [c.id for c in a.cases if c.id in res_a and c.id in res_b]
        if not shared_ids:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY, "The selected runs share no cases"
            )

        def grade_pass(result: Any) -> bool | None:
            for g in result.grades:
                if g.grader == grader:
                    return g.passed if isinstance(g.passed, bool) else None
            return None

        paired_a: list[bool] = []
        paired_b: list[bool] = []
        compared: list[ComparedCase] = []
        for cid in shared_ids:
            case = cases_a[cid]
            ra, rb = res_a[cid], res_b[cid]
            pa, pb = grade_pass(ra), grade_pass(rb)
            if pa is not None and pb is not None:
                paired_a.append(pa)
                paired_b.append(pb)
            compared.append(
                ComparedCase(
                    case_id=cid,
                    question=case.question,
                    expected_behavior=case.expected_behavior.value,
                    reference_answer=case.reference_answer,
                    answer_a=ra.generation.answer if ra.generation else ra.error,
                    answer_b=rb.generation.answer if rb.generation else rb.error,
                    passed_a=pa,
                    passed_b=pb,
                    changed=(pa is not None and pb is not None and pa != pb),
                )
            )
        if not paired_a:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                f"No shared cases graded by {grader!r}",
            )
        test = mcnemar_exact(paired_a, paired_b)
        return RunComparison(
            run_a=a.id,
            run_b=b.id,
            name_a=f"{a.name} ({a.model})",
            name_b=f"{b.name} ({b.model})",
            variant_a=va,
            variant_b=vb,
            grader=grader,
            shared_cases=len(paired_a),
            a_passed=sum(paired_a),
            b_passed=sum(paired_b),
            a_only=test.a_only,
            b_only=test.b_only,
            both=test.both,
            neither=test.neither,
            p_value=round(test.p_value, 4),
            cases=compared,
        )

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
            updated = (done + 1, total_)
            progress[report.id] = updated
            publish(report.id, {"type": "progress", "done": updated[0], "total": updated[1]})

        async def execute() -> None:
            try:
                await runner.run(report, on_result=on_result)
            except Exception:  # status and error are recorded on the report
                pass
            finally:
                store.save(report)
                progress.pop(report.id, None)
                publish(report.id, {"type": "done", "status": report.status})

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
