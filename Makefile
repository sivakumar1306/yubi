IMAGE ?= prism-valuation:latest
ART   ?= $(CURDIR)/artifacts

.PHONY: run test serve bench lint local-run local-test local-serve clean

## One command: build container, run simulation + walk-forward backtest + report (~1.5 min)
run:
	docker build -t $(IMAGE) .
	mkdir -p $(ART) && chmod 777 $(ART)
	docker run --rm -v $(ART):/app/artifacts $(IMAGE)
	@echo "Report: $(ART)/report.html   Summary: $(ART)/summary.json"

## Full automated test suite (unit, property-based, invariant, adversarial, API) inside the container
test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q

## Analyst dashboard + REST API on http://localhost:8000 (requires `make run` first)
serve:
	docker run --rm -p 8000:8000 -v $(ART):/app/artifacts $(IMAGE) python -m prism serve --artifacts /app/artifacts

bench:
	docker run --rm $(IMAGE) python -m prism bench

## Static checks (ruff: pyflakes, bugbear, pycodestyle, isort, formatting)
lint:
	ruff check src tests
	ruff format --check src tests

# ---- without Docker (Python 3.11+): pip install --no-deps -r requirements.lock
local-run:
	PYTHONPATH=src python -m prism run --out artifacts
local-test:
	PYTHONPATH=src python -m pytest -q
local-serve:
	PYTHONPATH=src python -m prism serve --artifacts artifacts

clean:
	rm -rf artifacts .pytest_cache .hypothesis
