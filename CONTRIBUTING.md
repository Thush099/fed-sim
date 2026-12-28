# Contributing

```bash
uv sync --extra dev
uv run ruff check .
uv run mypy src config.py main.py
uv run pytest --cov=src --cov-report=term-missing --cov-fail-under=80
```
