"""Generate M3 beta-fit JSON results and a diagnostic PNG figure."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdm_attn.analysis.beta_fit import (
    bipolar_cosine_similarity,
    fit_beta,
)
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count

_ROOT = Path(__file__).resolve().parents[1]
_DIMENSION = 64
_RADII = (5, 15)


def _configuration() -> dict[str, object]:
    """Describe the deterministic analytic fit configurations for Eqs. 2 and 10."""
    return {
        "dimension": _DIMENSION,
        "radii": list(_RADII),
        "default_fit": "0 <= d_v < d",
        "sensitivity_fit": "0 <= d_v <= 2d",
    }


def _source_revision() -> str | None:
    """Return the latest commit containing this generator, when available."""
    completed = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={_ROOT.as_posix()}",
            "log",
            "-1",
            "--format=%H",
            "--",
            "scripts/run_m3_beta_fit.py",
        ],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    revision = completed.stdout.strip()
    return revision or None


def _fit_record(radius: int) -> dict[str, object]:
    """Compute an Eq. 2 curve and default/sensitivity Eq. 10 fits."""
    sensitivity_end = min(_DIMENSION + 1, 2 * radius + 1)
    default_fit = fit_beta(_DIMENSION, radius)
    sensitivity_fit = fit_beta(
        _DIMENSION,
        radius,
        fit_max_distance_exclusive=sensitivity_end,
    )
    distances = list(range(_DIMENSION + 1))
    cosines = [
        bipolar_cosine_similarity(distance, _DIMENSION) for distance in distances
    ]
    counts = [
        hamming_ball_intersection_count(_DIMENSION, radius, distance)
        for distance in distances
    ]
    predictions = [
        math.exp(default_fit.log_c3 + default_fit.beta * cosine) for cosine in cosines
    ]
    return {
        "radius": radius,
        "distances": distances,
        "cosine_similarities": cosines,
        "intersection_counts": counts,
        "default_fit": asdict(default_fit),
        "default_fit_counts": predictions,
        "sensitivity_fit": asdict(sensitivity_fit),
    }


def _make_figure(json_path: Path, figure_path: Path) -> None:
    """Render the stored Eq. 2 curves and Eq. 10 extrapolations as a PNG."""
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    fits: list[dict[str, Any]] = payload["fits"]
    figure, axes = plt.subplots(len(fits), 1, figsize=(9, 8), sharex=True)
    axes_array = np.atleast_1d(axes).ravel()
    for axis, record in zip(axes_array, fits, strict=True):
        radius = int(record["radius"])
        distances = record["distances"]
        counts = record["intersection_counts"]
        positive = [
            (d, count) for d, count in zip(distances, counts, strict=True) if count
        ]
        fit = record["default_fit"]
        axis.scatter(
            [distance for distance, _ in positive],
            [count for _, count in positive],
            s=20,
            label="Exact Eq. 2 intersection",
        )
        axis.plot(
            distances,
            record["default_fit_counts"],
            linestyle="--",
            label="Eq. 10 exponential fit, extrapolated",
        )
        axis.axvspan(
            float(fit["fit_min_distance"]) - 0.5,
            float(fit["fit_max_distance_exclusive"]) - 0.5,
            alpha=0.12,
            color="tab:blue",
            label="Fit data: d_v < d",
        )
        axis.axvline(2 * radius + 0.5, color="black", linestyle=":", linewidth=1.0)
        axis.set_yscale("log")
        axis.set_ylabel("Intersection count")
        axis.set_title(f"n={payload['dimension']}, d={radius}")
        axis.grid(True, which="both", alpha=0.2)
        axis.legend(loc="best", fontsize="small")
    axes_array[-1].set_xlabel("Hamming center distance d_v")
    figure.suptitle("Binary SDM intersection and Eq. 10 beta fit")
    figure.tight_layout()
    figure.savefig(
        figure_path,
        dpi=160,
        metadata={"Software": "sdm-attn M3 beta-fit generator"},
    )
    plt.close(figure)


def generate_m3_artifacts(output_directory: Path) -> tuple[Path, Path]:
    """Write M3 JSON results and a figure rendered from the saved JSON."""
    started = time.perf_counter()
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = _configuration()
    canonical_config = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()
    fits = [_fit_record(radius) for radius in _RADII]
    manifest = {
        "source_revision": _source_revision(),
        "configuration_sha256": config_hash,
        "python_version": platform.python_version(),
        "dependency_versions": {
            "numpy": np.__version__,
            "matplotlib": version("matplotlib"),
        },
        "random_seed": None,
        "randomness": "none; exact analytic calculation",
        "wall_time_seconds": round(time.perf_counter() - started, 6),
    }
    payload = {
        "paper": {
            "title": "Attention Approximates Sparse Distributed Memory",
            "version": "arXiv:2111.05498v2",
            "url": "https://arxiv.org/html/2111.05498v2",
            "equations": [2, 5, 10],
        },
        "dimension": _DIMENSION,
        "fit_policy": {
            "default": "0 <= d_v < d",
            "sensitivity": "0 <= d_v <= 2d",
            "zero_intersections": "excluded from logarithmic regression and reported",
        },
        "fits": fits,
        "manifest": manifest,
    }
    json_path = output_directory / "m3_beta_fit.json"
    figure_path = output_directory / "m3_beta_fit.png"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _make_figure(json_path, figure_path)
    return json_path, figure_path


def main() -> None:
    """Run the deterministic M3 report generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "results",
        help="directory for generated JSON results and PNG figure",
    )
    arguments = parser.parse_args()
    json_path, figure_path = generate_m3_artifacts(arguments.output_dir)
    print(f"Generated {json_path}")
    print(f"Generated {figure_path}")


if __name__ == "__main__":
    main()
