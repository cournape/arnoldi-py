.PHONY: lint tests tests-all readme

lint:
	ruff check src tests

tests:
	uv run --no-dev --group test pytest tests -s

# Run the python code blocks of README.md (pytest-markdown-docs)
readme:
	uv run --no-dev --group test pytest --markdown-docs README.md --no-cov

tests-all: lint tests readme
