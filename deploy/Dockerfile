# syntax=docker/dockerfile:1

# Slim demo image for the free 512 MB Render instance.
# Heuristics run in-process. DeepSeek is called only on allow, via env key
# (never baked into the image). No MiniLM / fastembed: they do not fit RAM.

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
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RAG_VALIDATOR_SEMANTIC=0

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /dist /tmp/dist
RUN pip install /tmp/dist/*.whl \
    && pip install "streamlit>=1.30" "fastapi>=0.110" "uvicorn[standard]>=0.29" "pydantic>=2.0" \
    && rm -rf /tmp/dist

COPY demo_app.py demo_scenarios.py validator.py /app/
COPY deploy/api.py deploy/__init__.py deploy/demo_entrypoint.py /app/deploy/
COPY security_rules.yaml semantic_signatures.yaml /app/
COPY .streamlit /app/.streamlit

USER appuser

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8501'); r=urllib.request.urlopen('http://127.0.0.1:%s/_stcore/health'%p, timeout=3); sys.exit(0 if r.status==200 else 1)"

CMD ["python", "-m", "deploy.demo_entrypoint"]
