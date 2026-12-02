# Usage: make install | test | lint | format | lock | hooks | clean
# Windows without make: use .\make.ps1 <target> instead.

ifeq ($(OS),Windows_NT)
  BASE_PY ?= py -3.11
  VENV_PY := .venv/Scripts/python.exe
else
  BASE_PY ?= python3.11
  VENV_PY := .venv/bin/python
endif

.PHONY: install venv lock test lint format hooks clean

venv:
	$(BASE_PY) -m venv .venv

install: venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt
	$(VENV_PY) -m pre_commit install --install-hooks
	$(VENV_PY) -m pre_commit install --hook-type pre-push
	$(VENV_PY) -m nbstripout --install

lock:
	$(VENV_PY) -m pip install pip-tools
	$(VENV_PY) -m piptools compile --strip-extras --upgrade --output-file requirements.txt requirements.in

test:
	$(VENV_PY) -m pytest

lint:
	$(VENV_PY) -m ruff check .
	$(VENV_PY) -m black --check .

format:
	$(VENV_PY) -m ruff check --fix .
	$(VENV_PY) -m black .

hooks:
	$(VENV_PY) -m pre_commit run --all-files

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
