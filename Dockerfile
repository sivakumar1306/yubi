# Reproducible build: base image pinned by digest, full dependency closure pinned
# by exact version (requirements.lock) and installed with --no-deps.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home prism && mkdir -p /app/artifacts && chown -R prism /app
USER prism

EXPOSE 8000
# default: end-to-end simulate -> walk-forward backtest -> report (< 3 min)
CMD ["python", "-m", "prism", "run", "--out", "/app/artifacts"]
