UV ?= uv

.PHONY: sync test quality format-check lint typecheck precommit m6 render-readme

sync:
	$(UV) sync --locked --extra test --extra quality --extra gpt2

test:
	$(UV) run pytest --cov=sdm_attn --cov-report=term-missing

format-check:
	$(UV) run ruff format --check src tests scripts

lint:
	$(UV) run ruff check src tests scripts

typecheck:
	$(UV) run mypy src/sdm_attn

quality: format-check lint typecheck

precommit:
	$(UV) run pre-commit run --all-files

m6:
	$(UV) run sdm-attn gpt2-beta --config configs/m6_gpt2.yaml

render-readme:
	$(UV) run python scripts/render_readme.py
