# Offline CI/CD and Tag-Triggered Release Workflow

This repository uses two GitHub Actions workflows:

- [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) — runs on every `push` and `pull_request` with `permissions: { contents: read }`.
- [`.github/workflows/release.yml`](../.github/workflows/release.yml) — runs **only** on Git tags matching `v*` (`on.push.tags: ["v*"]`).

## Security and Least-Privilege Model

- **Zero default permissions:** `release.yml` sets top-level `permissions: {}`.
- **Job isolation:**
  - `verify-offline` (`contents: read`): installs locked dependencies (`uv sync --locked`) and runs offline pytest (`>= 90%` coverage), bounded smoke profiles (`configs/smoke.yaml`, `configs/m7_smoke.yaml`), idempotent `README.md` verification (`scripts/render_readme.py` + `git diff --exit-code README.md`), Ruff format/check, and strict `mypy`.
  - `build-artifacts` (`contents: read`): builds the Python wheel and sdist (`uv build`), packages the offline results/figures/docs/configs bundle, and generates `SHA256SUMS.txt`.
  - `publish-release` (`contents: write` **only**): downloads `release-dist`, verifies `sha256sum -c SHA256SUMS.txt`, and publishes a GitHub Release via `gh release create` using `GITHUB_TOKEN`.
- **Full commit SHA pinning:** Every third-party action in both `ci.yml` and `release.yml` is pinned to a verified 40-character Git commit SHA (with the tag recorded as a trailing comment).

## Offline Execution Guarantees

Both workflows set `PYTHONDONTWRITEBYTECODE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `SDM_OFFLINE_TESTS=1`. Together with the autouse socket guard in [`tests/conftest.py`](../tests/conftest.py), neither workflow downloads GPT-2 model weights or Standard Ebooks webpages, and neither runs full 10-seed grids.

## Packaged Artifacts and Publishing Scope

Each `v*` GitHub Release attaches:

1. Python wheel (`sdm_attention-*.whl`) and source distribution (`sdm_attention-*.tar.gz`).
2. Deterministic offline artifacts archive (`kanerva-sdm-offline-artifacts-<tag>.tar.gz`) containing `README.md`, `LICENSE`, `configs/`, `docs/`, and `results/` (`results/*.json`, `results/*.png`, and `results/kanerva_sdm_working_demo.mp4`).
3. `SHA256SUMS.txt` covering the wheel, sdist, and offline artifacts archive (verified before release creation).

**No PyPI publishing** is configured or performed; artifacts are published exclusively as GitHub Release assets.

## Reproducibility (`SOURCE_DATE_EPOCH`) and Caveats

- `build-artifacts` exports `SOURCE_DATE_EPOCH="$(git log -1 --pretty=%ct)"` from the tagged commit before building.
- The offline artifacts bundle is created with `GZIP=-n tar --sort=name --mtime="@${SOURCE_DATE_EPOCH}" --owner=0 --group=0 --numeric-owner -czf ...`, normalizing file ordering, timestamps, ownership metadata, and gzip headers.
- **Honest caveat on byte-for-byte identity:** While `SOURCE_DATE_EPOCH` normalizes archive timestamps inside `uv build`, the Python wheel and sdist are **not guaranteed to be byte-identical** across different runner images or unpinned build-backend patch updates (for example, `setuptools>=68,<76` resolved inside the isolated build environment). `SHA256SUMS.txt` records the exact digest of every artifact produced by the release run.
