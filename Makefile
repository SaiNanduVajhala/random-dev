UV ?= uv

.PHONY: sync test test-offline quality format-check lint typecheck precommit m3 m4 m5-pilot m6 fr11 m7-smoke m7-full render-readme

sync:
	$(UV) sync --locked --extra test --extra quality --extra gpt2

test:
	$(UV) run pytest --cov=sdm_attn --cov-report=term-missing

test-offline:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SDM_OFFLINE_TESTS=1 $(UV) run pytest --cov=sdm_attn --cov-report=term-missing

format-check:
	$(UV) run ruff format --check src tests scripts

lint:
	$(UV) run ruff check src tests scripts

typecheck:
	$(UV) run mypy src/sdm_attn

quality: format-check lint typecheck

precommit:
	$(UV) run pre-commit run --all-files

m3:
	$(UV) run python scripts/run_m3_beta_fit.py

m4:
	$(UV) run python scripts/run_m4_continuous.py

m5-pilot:
	$(UV) run sdm-attn pilot --config configs/pilot.yaml

m6:
	$(UV) run sdm-attn gpt2-beta --config configs/m6_gpt2.yaml --cache-dir .m6-cache

fr11:
	$(UV) run python scripts/run_fr11_optimal_d.py

m7-smoke:
	$(UV) run python scripts/run_m7_correlated.py --config configs/m7_smoke.yaml

m7-full:
	$(UV) run python scripts/run_m7_correlated.py --config configs/m7_full.yaml

render-readme:
	$(UV) run python scripts/render_readme.py
