"""Typer + Rich CLI for VerdictLab."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from verdictlab.config import Settings
from verdictlab.datasets import (
    export_blind_worksheet,
    generate_benchmark_dataset,
    import_human_csv,
    load_dataset_bundle,
    save_dataset_bundle,
)
from verdictlab.domain.models import ReviewStatus
from verdictlab.domain.rubrics import get_rubric
from verdictlab.orchestrator import EvalOrchestrator
from verdictlab.reporting import write_report
from verdictlab.statistics import compute_human_baseline
from verdictlab.storage import AuditStore

app = typer.Typer(
    name="verdictlab",
    help="VerdictLab: Calibrated LLM-as-a-Judge with Bias Diagnostics, Human Calibration, and CI Gates.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def generate(
    output_dir: Path = typer.Option(Path("data"), help="Target dataset directory."),
    items_per_category: int = typer.Option(72, help="In-domain items per category (5 categories)."),
    ood_count: int = typer.Option(60, help="Out-of-distribution items."),
    seed: int = typer.Option(20260914, help="Deterministic RNG seed."),
) -> None:
    """Generate the versioned synthetic enterprise technical support benchmark."""
    bundle = generate_benchmark_dataset(
        seed=seed, items_per_category=items_per_category, ood_count=ood_count
    )
    save_dataset_bundle(output_dir, bundle)
    console.print(
        f"[green]Generated dataset[/green] `{bundle.manifest.dataset_version}` "
        f"(total={bundle.manifest.n_total}, cal={bundle.manifest.n_calibration}, "
        f"eval={bundle.manifest.n_evaluation}, ood={bundle.manifest.n_ood}, "
        f"labels={bundle.manifest.n_labels}, hash={bundle.manifest.dataset_hash})"
    )


@app.command()
def run(
    data_dir: Path = typer.Option(Path("data"), help="Versioned dataset directory."),
    rubric: str = typer.Option("support_v2", help="Rubric version (support_v1 | support_v2)."),
    calibration_method: str = typer.Option("auto", help="linear | isotonic | auto"),
    binary_calibration: str = typer.Option("platt", help="platt | temperature"),
) -> None:
    """Execute full Stages A-G pipeline, bias probes, calibration, ensemble, drift, and CI gates."""
    settings = Settings(data_dir=data_dir)
    bundle = load_dataset_bundle(data_dir)
    orch = EvalOrchestrator(settings)
    payload = orch.run_full_pipeline(
        bundle,
        rubric_version=rubric,
        calibration_method=calibration_method,
        binary_calibration=binary_calibration,
    )
    report_path = write_report(payload, settings.artifacts_dir / "EVAL_REPORT.md")
    s = payload["run"]["summary"]
    table = Table(title=f"VerdictLab Run Summary ({payload['run']['id']})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    for k, v in s.items():
        table.add_row(k, str(v))
    console.print(table)
    console.print(f"[green]Report written:[/green] {report_path}")


@app.command("export-annotation")
def export_annotation(
    data_dir: Path = typer.Option(Path("data")),
    output_csv: Path = typer.Option(Path("data/annotations/blind_worksheet.csv")),
    limit: int = typer.Option(60, help="Number of items to include."),
    seed: int = typer.Option(42),
) -> None:
    """Export a blinded, randomized-order CSV worksheet for real human annotators."""
    bundle = load_dataset_bundle(data_dir)
    items = (bundle.calibration_items + bundle.evaluation_items)[:limit]
    path = export_blind_worksheet(items, output_csv, seed=seed)
    console.print(f"[green]Exported {len(items)} blinded items to[/green] {path}")


@app.command("import-human")
def import_human(
    csv_path: Path = typer.Argument(..., help="Completed blind annotation CSV."),
    output_jsonl: Path = typer.Option(Path("data/annotations/human_verified_labels.jsonl")),
    rubric: str = typer.Option("support_v2"),
) -> None:
    """Validate and import real human labels, computing inter-rater agreement immediately."""
    labels = import_human_csv(csv_path, output_jsonl, rubric_version=rubric)
    r = get_rubric(rubric)
    stats = compute_human_baseline(labels, r.dimension_names, [b.name for b in r.binary_checks])
    console.print(
        f"[green]Imported {len(labels)} verified labels[/green] -> {output_jsonl} "
        f"(raters={stats['n_raters']}, mean_qwk={stats['mean_dimension_qwk']})"
    )


@app.command()
def report(
    run_json: Path = typer.Option(Path("artifacts/latest_run.json")),
    output_md: Path = typer.Option(Path("artifacts/EVAL_REPORT.md")),
) -> None:
    """Render Markdown evaluation report from a completed run JSON."""
    payload = json.loads(run_json.read_text(encoding="utf-8"))
    out = write_report(payload, output_md)
    console.print(f"[green]Report generated:[/green] {out}")


@app.command("review-list")
def review_list(
    db_path: Path = typer.Option(Path("artifacts/verdictlab.db")),
    status: str = typer.Option("pending", help="pending | approved | overridden | dismissed"),
    limit: int = typer.Option(20),
) -> None:
    """List escalated items waiting in the human review queue."""
    try:
        review_status = ReviewStatus(status)
    except ValueError as exc:
        valid = ", ".join(s.value for s in ReviewStatus)
        console.print(f"[red]Invalid status '{status}'.[/red] Expected one of: {valid}")
        raise typer.Exit(code=2) from exc
    store = AuditStore(db_path)
    items = store.list_review_items(status=review_status, limit=limit)
    table = Table(title=f"Human Review Queue ({status}, showing {len(items)})")
    table.add_column("Review ID")
    table.add_column("Item")
    table.add_column("Category")
    table.add_column("Priority")
    table.add_column("Conf", justify="right")
    table.add_column("Reasons")
    for it in items:
        table.add_row(it.review_id, it.item_id, it.category, it.priority, f"{it.confidence:.2f}", ", ".join(it.reasons))
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False),
) -> None:
    """Start the VerdictLab FastAPI server and interactive dashboard UI."""
    import uvicorn

    console.print(f"[cyan]Starting VerdictLab server at http://{host}:{port}[/cyan]")
    uvicorn.run("verdictlab.api.app:create_app", factory=True, host=host, port=port, reload=reload)
