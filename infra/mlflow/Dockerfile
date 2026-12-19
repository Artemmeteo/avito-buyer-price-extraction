FROM ghcr.io/astral-sh/uv:0.13.7-python3.12-trixie-slim@sha256:d4a752dd52f42e0c508bb0b6a912f15922bb32e42f66af30671c3fdc0d759f21

WORKDIR /opt/mlflow
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --locked --no-dev --no-install-project
ENV PATH="/opt/mlflow/.venv/bin:${PATH}"

RUN useradd --uid 10001 --create-home mlflow
COPY init_bucket.py start.py /opt/mlflow/
USER mlflow
WORKDIR /home/mlflow
