"""Generate M4 continuous-intersection JSON results and a diagnostic PNG."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SOURCE_PATH = str(_ROOT / "src")
if _SOURCE_PATH not in sys.path:
    sys.path.insert(0, _SOURCE_PATH)

from sdm_attn.sdm.continuous import continuous_intersection  # noqa: E402
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count  # noqa: E402

_DIMENSION = 64
_RADIUS = 5
_CENTER_DISTANCES = tuple(range(21))


def _configuration() -> dict[str, object]:
    """Describe the deterministic Eq. 22 and Eq. 2 diagnostic grid."""
    return {
        "dimension": _DIMENSION,
        "radius": _RADIUS,
        "center_distances": list(_CENTER_DISTANCES),
        "center_cosine_grid": "1 - 2*center_distance/dimension",
    }


def _source_revision() -> str | None:
    """Return the current committed source revision, when available."""
    completed = subprocess.run(
        ["git", "-c", f"safe.directory={_ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    revision = completed.stdout.strip()
    return revision or None


def _unit_pair(cosine: float) -> tuple[np.ndarray, np.ndarray]:
    """Build unit centers for one analytic Eq. 22 separation sample."""
    query = np.zeros(_DIMENSION, dtype=np.float64)
    pattern = np.zeros(_DIMENSION, dtype=np.float64)
    query[0] = 1.0
    pattern[0] = cosine
    pattern[1] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return query, pattern


def _record(center_distance: int, sphere_area: float) -> dict[str, object]:
    """Compute continuous Eq. 22 area and exact binary Eq. 2 support."""
    cosine = 1.0 - 2.0 * center_distance / _DIMENSION
    query, pattern = _unit_pair(cosine)
    continuous_area = continuous_intersection(query, pattern, _RADIUS)
    binary_count = hamming_ball_intersection_count(_DIMENSION, _RADIUS, center_distance)
    return {
        "center_distance": center_distance,
        "center_cosine": cosine,
        "continuous_surface_area": continuous_area,
        "continuous_surface_fraction": continuous_area / sphere_area,
        "binary_intersection_count": binary_count,
        "binary_intersection_fraction": binary_count / (1 << _DIMENSION),
    }


def _make_figure(json_path: Path, figure_path: Path) -> None:
    """Plot the stored continuous surface and binary support fractions."""
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = payload["samples"]
    distances = [int(record["center_distance"]) for record in records]
    continuous = [float(record["continuous_surface_fraction"]) for record in records]
    binary = [float(record["binary_intersection_fraction"]) for record in records]
    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(distances, continuous, marker="o", label="Eq. 22 cap surface / sphere")
    axis.plot(distances, binary, marker="s", label="Eq. 2 count / binary space")
    axis.axvline(2 * _RADIUS, color="black", linestyle=":", label="binary 2d cutoff")
    axis.set_yscale("log")
    axis.set_xlabel("Center-distance grid (cosine = 1 − 2d_v/n)")
    axis.set_ylabel("Overlap fraction in each space (separate scales)")
    axis.set_title(f"Continuous and binary SDM overlap (n={_DIMENSION}, d={_RADIUS})")
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(loc="best", fontsize="small")
    figure.tight_layout()
    figure.savefig(
        figure_path,
        dpi=160,
        metadata={"Software": "sdm-attn M4 continuous-intersection generator"},
    )
    plt.close(figure)


def generate_m4_artifacts(output_directory: Path) -> tuple[Path, Path]:
    """Write M4 JSON results and a figure rendered from the saved JSON."""
    started = time.perf_counter()
    output_directory.mkdir(parents=True, exist_ok=True)
    configuration = _configuration()
    encoded_config = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    config_hash = hashlib.sha256(encoded_config.encode("utf-8")).hexdigest()
    sphere_area = 2.0 * math.pi ** (_DIMENSION / 2.0) / math.gamma(_DIMENSION / 2.0)
    samples = [_record(distance, sphere_area) for distance in _CENTER_DISTANCES]
    beyond_cutoff = [
        int(record["center_distance"])
        for record in samples
        if int(record["center_distance"]) > 2 * _RADIUS
        and float(record["continuous_surface_area"]) > 0.0
        and int(record["binary_intersection_count"]) == 0
    ]
    manifest = {
        "source_revision": _source_revision(),
        "configuration_sha256": config_hash,
        "python_version": platform.python_version(),
        "dependency_versions": {
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "matplotlib": version("matplotlib"),
        },
        "random_seed": None,
        "randomness": "none; deterministic analytic calculation",
        "wall_time_seconds": round(time.perf_counter() - started, 6),
    }
    payload = {
        "paper": {
            "title": "Attention Approximates Sparse Distributed Memory",
            "version": "arXiv:2111.05498v2",
            "url": "https://arxiv.org/html/2111.05498v2",
            "equations": [2, 22],
        },
        **configuration,
        "continuous_positive_beyond_binary_cutoff": beyond_cutoff,
        "samples": samples,
        "manifest": manifest,
    }
    json_path = output_directory / "m4_continuous.json"
    figure_path = output_directory / "m4_continuous_intersection.png"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _make_figure(json_path, figure_path)
    return json_path, figure_path


def main() -> None:
    """Run the deterministic M4 result generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "results",
        help="directory for generated JSON results and PNG figure",
    )
    arguments = parser.parse_args()
    json_path, figure_path = generate_m4_artifacts(arguments.output_dir)
    print(f"Generated {json_path}")
    print(f"Generated {figure_path}")


if __name__ == "__main__":
    main()
