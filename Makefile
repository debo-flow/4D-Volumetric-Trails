.PHONY: setup doctor demo serve test lint audit zip

setup:
	uv sync --extra ort --group dev

doctor:
	uv run volumetric-trails doctor

demo:
	uv run volumetric-trails demo --output demo_output --frames 48

serve:
	uv run volumetric-trails serve --data-dir demo_output

test:
	uv run python -X warn_default_encoding -m pytest -q --cov=volumetric_trails

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests
	uv run pyright src

audit:
	uv run pip-audit --strict

zip:
	uv run volumetric-trails package-zip
