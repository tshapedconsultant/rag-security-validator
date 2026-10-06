# syntax=docker/dockerfile:1

# Multi-stage build for the RAG Security Validator.
# Stage 1 builds a wheel; stage 2 is a slim runtime that ships both the
# Streamlit demo (port 8501) and the FastAPI service (port 8000).

FROM python:3.12-slim AS builder
WORKDIR /src
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY . /src
RUN python -m pip install --upgrade pip build \
    && python -m build --wheel --outdir /dist

FROM python:3.12-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Create an unprivileged user.
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

# Install the built wheel with the demo + api extras.
COPY --from=builder /dist /tmp/dist
RUN pip install /tmp/dist/*.whl \
    && pip install "streamlit>=1.30" "fastapi>=0.110" "uvicorn[standard]>=0.29" "pydantic>=2.0" \
    && rm -rf /tmp/dist

# App files needed at runtime (demo UI, API service and YAML config).
COPY demo_app.py demo_scenarios.py validator.py /app/
COPY deploy/api.py deploy/__init__.py deploy/demo_entrypoint.py /app/deploy/
COPY security_rules.yaml semantic_signatures.yaml /app/
COPY .streamlit /app/.streamlit

USER appuser

EXPOSE 8501 8000

# PORT is injected by Render, Fly, and Cloud Run. Local docker run leaves it
# unset, and the entrypoint falls back to 8501.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8501'); r=urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health'%p, timeout=3); sys.exit(0 if r.status==200 else 1)"

# Default command runs the interactive demo. Override the command (see
# docker-compose.yml) to run the API instead.
CMD ["python", "-m", "deploy.demo_entrypoint"]
