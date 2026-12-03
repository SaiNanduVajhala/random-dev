"""M6 Typer command tests without network or model downloads."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

import sdm_attn.cli as cli


def test_gpt2_beta_cli_forwards_config_and_output_paths(
    monkeypatch: object, tmp_path: Path
) -> None:
    """Engineering CLI forwards paths to the M6 artifact generator."""
    config = tmp_path / "m6.yaml"
    config.write_text("profile: full\n", encoding="utf-8")
    output = tmp_path / "m6.json"
    figure = tmp_path / "m6.png"
    calls: list[tuple[Path, Path, Path, Path | None]] = []

    def fake_generate(
        config_path: Path,
        output_path: Path,
        figure_path: Path,
        *,
        cache_dir: Path | None = None,
    ) -> tuple[Path, Path]:
        calls.append((config_path, output_path, figure_path, cache_dir))
        return output_path, figure_path

    monkeypatch.setattr(cli, "generate_m6_artifacts", fake_generate)
    result = CliRunner().invoke(
        cli.app,
        [
            "gpt2-beta",
            "--config",
            str(config),
            "--output",
            str(output),
            "--figure",
            str(figure),
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [(config, output, figure, None)]
    assert str(output) in result.stdout and str(figure) in result.stdout


def test_gpt2_beta_cli_reports_generation_errors(
    monkeypatch: object, tmp_path: Path
) -> None:
    """Engineering CLI returns a clear nonzero result when analysis fails."""
    config = tmp_path / "m6.yaml"
    config.write_text("profile: full\n", encoding="utf-8")

    def fail_generate(*_args: Path, **_kwargs: Path | None) -> tuple[Path, Path]:
        raise RuntimeError("determinism check failed")

    monkeypatch.setattr(cli, "generate_m6_artifacts", fail_generate)
    result = CliRunner().invoke(cli.app, ["gpt2-beta", "--config", str(config)])

    assert result.exit_code == 1
    assert "determinism check failed" in result.output
