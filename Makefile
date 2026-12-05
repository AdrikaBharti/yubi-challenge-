PY ?= python

.PHONY: run test docker-build docker-run

run:
	$(PY) -m src.run_all

test:
	$(PY) -m pytest -q

docker-build:
	docker build -t yubi-valuation .

docker-run: docker-build
	docker run --rm -v "$(CURDIR)/results:/app/results" yubi-valuation