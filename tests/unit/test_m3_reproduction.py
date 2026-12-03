"""M3 integration test for the generated beta-fit artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_m3_beta_fit import generate_m3_artifacts


def test_m3_generator_writes_results_json_and_figure(tmp_path: Path) -> None:
    json_path, figure_path = generate_m3_artifacts(tmp_path)

    assert json_path.is_file()
    assert figure_path.is_file()
    assert figure_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dimension"] == 64
    assert [item["radius"] for item in payload["fits"]] == [5, 15]
    assert payload["fits"][0]["default_fit"]["fit_max_distance_exclusive"] == 5
    assert payload["fits"][0]["sensitivity_fit"]["fit_max_distance_exclusive"] == 11
    assert payload["manifest"]["random_seed"] is None
