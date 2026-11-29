PY ?= .venv/bin/python
CONFIG ?= configs/shakespeare_char.yaml

.PHONY: setup test lint format train colab-zip clean

setup: ## Create .venv with Python 3.12 and install BabyGPT with dev tools
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev,plot]"

test: ## Run the test suite
	$(PY) -m pytest

lint: ## Lint and check formatting
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format: ## Auto-fix lint issues and format code
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

train: ## Train with CONFIG=configs/<run>.yaml (available from Phase 1)
	$(PY) -m babygpt.train.pretrain --config $(CONFIG)

colab-zip: ## Bundle the code for uploading to Colab: dist/babygpt-code.zip
	mkdir -p dist
	rm -f dist/babygpt-code.zip
	zip -qr dist/babygpt-code.zip babygpt configs scripts tests tokenizers pyproject.toml README.md Makefile \
		-x "*/__pycache__/*" "*.pyc"
	@echo "wrote dist/babygpt-code.zip"

clean: ## Remove caches
	rm -rf .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -name __pycache__ -type d -exec rm -rf {} +
