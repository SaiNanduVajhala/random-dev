"""Typer commands for validated M5 retrieval experiments."""

from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

from sdm_attn.experiments.gpt2_pipeline import generate_m6_artifacts
from sdm_attn.experiments.runner import (
    estimate_run_resources,
    plot_full_result,
    plot_pilot_result,
    run_full,
    run_pilot,
)
from sdm_attn.utils.config import M5Config, load_m5_config

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _load_config(path: Path) -> M5Config:
    """Load user configuration and convert errors to CLI-friendly messages."""
    try:
        return load_m5_config(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise typer.BadParameter(str(error), param_hint="--config") from error


@app.command()
def validate(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),  # noqa: B008
) -> None:
    """Validate an M5 YAML profile before any memory allocation."""
    values = _load_config(config)
    typer.echo(
        json.dumps(
            {
                "profile": values.profile,
                "dimension": values.dimension,
                "finite_radius": values.finite_radius,
                "pattern_counts": values.pattern_counts,
                "eta_values": values.eta_values,
                "seed_count": len(values.seeds),
                "memory_budget_bytes": values.memory_budget_bytes,
            },
            indent=2,
        )
    )


@app.command()
def pilot(
    config: Path = typer.Option(..., "--config", exists=True, dir_okay=False),  # noqa: B008
    output: Path = typer.Option(Path("results/m5_pilot.json"), "--output"),  # noqa: B008
    figure: Path = typer.Option(Path("results/m5_pilot.png"), "--figure"),  # noqa: B008
) -> None:
    """Run the bounded pilot only and write generated JSON and a figure."""
    values = _load_config(config)
    result = run_pilot(values, output)
    plot_pilot_result(result, figure)
    typer.echo(f"Pilot JSON: {output}")
    typer.echo(f"Pilot figure: {figure}")


@app.command()
def full(
    config: Path = typer.Option(..., "--config"),  # noqa: B008
    pilot_results: Path = typer.Option(..., "--pilot-results"),  # noqa: B008
    output: Path = typer.Option(Path("results/m5_full.json"), "--output"),  # noqa: B008
    figure: Path = typer.Option(Path("results/m5_full.png"), "--figure"),  # noqa: B008
    confirm_full: bool = typer.Option(False, "--confirm-full"),  # noqa: B008
) -> None:
    """Run the full grid only after pilot review and explicit confirmation."""
    if not confirm_full:
        raise typer.BadParameter(
            "full grid requires post-pilot user approval; pass --confirm-full",
            param_hint="--confirm-full",
        )
    values = _load_config(config)
    resources = estimate_run_resources(values, pilot_results)
    typer.echo(f"Preflight estimate: {json.dumps(resources, sort_keys=True)}")
    result = run_full(
        values,
        output,
        pilot_results_path=pilot_results,
        user_approved=True,
    )
    plot_full_result(result, figure)
    typer.echo(f"Full JSON: {output}")
    typer.echo(f"Full figure: {figure}")


@app.command("gpt2-beta")
def gpt2_beta(
    config: Path = typer.Option(  # noqa: B008
        Path("configs/m6_gpt2.yaml"), "--config", exists=True, dir_okay=False
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("results/m6_gpt2_beta.json"), "--output"
    ),
    figure: Path = typer.Option(  # noqa: B008
        Path("results/m6_gpt2_beta.png"), "--figure"
    ),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", file_okay=False),  # noqa: B008
) -> None:
    """Run the approved GPT-2 effective-beta analysis and save JSON/PNG outputs."""
    try:
        result_path, figure_path = generate_m6_artifacts(
            config, output, figure, cache_dir=cache_dir
        )
    except (OSError, ValueError, RuntimeError) as error:
        typer.echo(f"M6 failed: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(f"M6 JSON: {result_path}")
    typer.echo(f"M6 figure: {figure_path}")
