.PHONY: help install install-no-pre-commit test lint typecheck fix pre-commit benchmark benchmark-text benchmark-image

help:
	@echo "Available targets:"
	@echo "  install                Install all dependencies and pre-commit hooks"
	@echo "  install-no-pre-commit  Install all dependencies"
	@echo "  test                   Run tests with coverage"
	@echo "  lint                   Run ruff and pydoclint"
	@echo "  typecheck              Run mypy"
	@echo "  fix                    Auto-fix lint issues and format"
	@echo "  pre-commit             Run all pre-commit hooks"
	@echo "  benchmark              Run text and image benchmarks"
	@echo "  benchmark-text         Run text benchmarks"
	@echo "  benchmark-image        Run image benchmarks"

install: install-no-pre-commit
	uv run pre-commit install

install-no-pre-commit:
	uv sync

test:
	uv run pytest --cov=semhash --cov-report=term-missing $(VERBOSITY)

lint:
	uv run ruff check semhash/ tests/ benchmarks/
	uv run pydoclint semhash/

typecheck:
	uv run mypy semhash/

fix:
	uv run ruff check --fix semhash/ tests/ benchmarks/
	uv run ruff format semhash/ tests/ benchmarks/

pre-commit:
	uv run pre-commit run --all-files

benchmark: benchmark-text benchmark-image

benchmark-text:
	uv run python -m benchmarks.run_text_benchmarks

benchmark-image:
	uv run python -m benchmarks.run_image_benchmarks
