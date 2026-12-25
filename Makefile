.PHONY: lint format fix check test complexity

lint:
	uv run --extra dev ruff check src tests

format:
	uv run --extra dev ruff format src tests

fix:
	uv run --extra dev ruff check --fix src tests
	$(MAKE) format

check: lint
	uv run --extra dev ruff format --check src tests

test:
	uv run --extra dev pytest

complexity:
	uv run --extra dev ruff check src tests --select C901
