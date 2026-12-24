FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

COPY data ./data
COPY experiments ./experiments

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "evallab.api:app", "--host", "0.0.0.0", "--port", "8000"]
