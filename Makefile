.PHONY: setup run dev test lint benchmark

setup:            ## Install everything and build the web app
	uv sync
	npm --prefix web ci
	npm --prefix web run build

run:              ## Start the app on http://localhost:8000
	uv run musiq serve

dev:              ## API and hot-reloading web app together, on http://localhost:5173
	@trap 'kill 0' EXIT; uv run musiq serve & npm --prefix web run dev

test:             ## All tests
	uv run pytest
	npm --prefix web test

lint:             ## Static checks
	uv run ruff check .
	uv run ruff format --check .
	npm --prefix web run typecheck

benchmark:        ## Retrain every agent and regenerate models/ and results/
	uv run musiq benchmark
