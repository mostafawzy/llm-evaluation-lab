"""``evallab`` command line interface."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .judge import calibrate as run_calibration
from .judge import load_human_labels
from .legacy import import_legacy
from .report import RunReport
from .runner import Runner, load_config
from .stats import mcnemar_exact
from .storage import Store

app = typer.Typer(help="Reproducible LLM evaluation experiments.", no_args_is_help=True)
console = Console()


def _pct(rate: float | None) -> str:
    return "–" if rate is None else f"{rate:.0%}"


def print_summary(report: RunReport) -> None:
    if report.summary is None:
        console.print("[yellow]No summary available[/]")
        return
    table = Table(title=f"{report.name} · {report.model} · run {report.id}")
    graders = sorted({g for v in report.summary.variants.values() for g in v.graders})
    has_retrieval = any(v.retrieval is not None for v in report.summary.variants.values())
    table.add_column("Variant")
    for grader in graders:
        table.add_column(grader, justify="right")
    if has_retrieval:
        table.add_column("Recall@k", justify="right")
        table.add_column("MRR", justify="right")
    for column in ("p50 ms", "p95 ms", "in tok", "out tok", "errors"):
        table.add_column(column, justify="right")
    for name, variant in report.summary.variants.items():
        cells = []
        for grader in graders:
            g = variant.graders.get(grader)
            if g is None or g.ci95 is None:
                cells.append("–")
            else:
                cells.append(
                    f"{g.passed}/{g.total} {_pct(g.rate)} [{g.ci95[0]:.0%}–{g.ci95[1]:.0%}]"
                )
        if has_retrieval:
            ret = variant.retrieval
            if ret is None or ret.recall_at_k is None:
                cells.extend(["–", "–"])
            else:
                cells.append(f"{ret.hits}/{ret.total} {_pct(ret.recall_at_k)} (@{ret.top_k})")
                cells.append(f"{ret.mrr:.3f}" if ret.mrr is not None else "–")
        table.add_row(
            name,
            *cells,
            str(variant.latency_ms_p50 or "–"),
            str(variant.latency_ms_p95 or "–"),
            str(variant.input_tokens or "–"),
            str(variant.output_tokens or "–"),
            str(variant.errors),
        )
    console.print(table)
    for c in report.summary.comparisons:
        console.print(
            f"[dim]McNemar ({c.grader}): {c.a} only {c.a_only}, {c.b} only {c.b_only}, "
            f"p = {c.p_value}[/]"
        )


@app.command()
def run(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Experiment YAML")],
    output: Annotated[
        Path | None, typer.Option(help="Also write the report as JSON (must not exist)")
    ] = None,
    save: Annotated[bool, typer.Option(help="Store the run in the database")] = True,
) -> None:
    """Run an experiment and print its summary."""
    if output and (output.exists() or output.is_symlink()):
        raise typer.BadParameter(f"{output} already exists. Choose a new path.")
    experiment = load_config(config)
    runner = Runner(experiment)
    report, _ = runner.prepare()
    store = Store() if save else None
    if store:
        store.save(report)
    total = len(report.cases) * len(experiment.prompts)
    done = 0

    def progress(_: object) -> None:
        nonlocal done
        done += 1
        console.print(f"[dim]{done}/{total}[/]", end="\r")

    try:
        report = asyncio.run(runner.run(report, on_result=progress))
    finally:
        if store:
            store.save(report)
    print_summary(report)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as file:
            file.write(report.model_dump_json(indent=2) + "\n")
        console.print(f"Saved report to {output}")
    errors = sum(r.error is not None for r in report.results)
    if errors:
        console.print(f"[red]{errors} generation(s) failed; see the report for details[/]")
        raise typer.Exit(1)


@app.command("list")
def list_runs(limit: int = 20) -> None:
    """List stored runs, newest first."""
    table = Table()
    table.add_column("ID", no_wrap=True, min_width=12)
    for column in ("Name", "Model", "Dataset", "Status", "Source", "Created"):
        table.add_column(column)
    for row in Store().list(limit):
        table.add_row(
            row.id,
            row.name,
            row.model,
            row.dataset,
            row.status,
            row.source,
            row.created_at.strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)


def _load(store: Store, run_id: str) -> RunReport:
    report = store.get(run_id)
    if report is None:
        raise typer.BadParameter(f"No run with ID {run_id}")
    return report


@app.command()
def show(run_id: str) -> None:
    """Print the summary of a stored run."""
    print_summary(_load(Store(), run_id))


@app.command()
def export(run_id: str) -> None:
    """Print a stored run as JSON."""
    typer.echo(_load(Store(), run_id).model_dump_json(indent=2))


@app.command()
def compare(
    run_a: str,
    run_b: str,
    grader: str = "behavior",
    variant_a: Annotated[str | None, typer.Option()] = None,
    variant_b: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Paired McNemar comparison of two stored runs on their shared cases."""
    store = Store()
    a, b = _load(store, run_a), _load(store, run_b)

    def outcomes(report: RunReport, variant: str | None) -> dict[str, bool]:
        variants = sorted({r.variant for r in report.results})
        if variant is None:
            if len(variants) != 1:
                raise typer.BadParameter(
                    f"Run {report.id} has variants {variants}; pass --variant-a/--variant-b"
                )
            variant = variants[0]
        return {
            r.case_id: bool(g.passed)
            for r in report.results
            if r.variant == variant
            for g in r.grades
            if g.grader == grader and g.passed is not None
        }

    oa, ob = outcomes(a, variant_a), outcomes(b, variant_b)
    shared = sorted(oa.keys() & ob.keys())
    if not shared:
        raise typer.BadParameter("The runs share no graded cases")
    test = mcnemar_exact([oa[c] for c in shared], [ob[c] for c in shared])
    console.print_json(
        json.dumps(
            {
                "grader": grader,
                "shared_cases": len(shared),
                "a_passed": sum(oa[c] for c in shared),
                "b_passed": sum(ob[c] for c in shared),
                "a_only": test.a_only,
                "b_only": test.b_only,
                "p_value": round(test.p_value, 4),
                "changed_cases": [c for c in shared if oa[c] != ob[c]],
            }
        )
    )


@app.command()
def calibrate(
    run_id: str,
    labels: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Human labels JSONL")],
    grader: str = "llm_judge",
    variant: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Measure agreement (Cohen's kappa) between an automated grader and human labels."""
    report = _load(Store(), run_id)
    try:
        result = run_calibration(report, load_human_labels(labels), grader=grader, variant=variant)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    console.print_json(result.model_dump_json())


@app.command()
def train(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Fine-tune YAML")],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate leakage, export SFT JSONL + Modelfile only"),
    ] = False,
) -> None:
    """Prepare SFT chat data, check split leakage, and run PEFT/LoRA fine-tuning."""
    from .finetune import load_finetune_config, run_lora_training

    try:
        manifest = run_lora_training(load_finetune_config(config), dry_run=dry_run)
    except (OSError, ValueError, RuntimeError) as error:
        raise typer.BadParameter(str(error)) from error
    console.print_json(manifest.model_dump_json())


@app.command("import-legacy")
def import_legacy_command(
    paths: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
) -> None:
    """Import reports written by the original prompt_benchmark / prompt_baseline scripts."""
    store = Store()
    for path in paths:
        report = import_legacy(path)
        store.save(report)
        console.print(f"Imported {path} as run {report.id}")


if __name__ == "__main__":  # pragma: no cover
    app()
