FROM python:3.11-slim

WORKDIR /app

# Package index, overridable at build time. Defaults to PyPI so the image builds correctly
# anywhere; a regional mirror belongs in docker-compose.override.yml, which is already the
# local-only layer, rather than baked in here.
ARG PIP_INDEX_URL=https://pypi.org/simple

COPY requirements.txt .
# --timeout / --retries are not tuning for their own sake: the default 15s read timeout aborts
# the whole build on one slow wheel, and the resulting error is a ReadTimeoutError buried in
# pip's traceback that reads like a dependency problem. A build that fails on a transient
# network hiccup cannot tell you whether your dependencies are correct.
RUN pip install --no-cache-dir \
      --index-url "$PIP_INDEX_URL" \
      --timeout 120 \
      --retries 5 \
      -r requirements.txt

COPY app/ app/
COPY scripts/ scripts/
COPY alembic/ alembic/
COPY tests/ tests/
COPY alembic.ini Dockerfile docker-compose.yml ./
ARG RAG_CODE_COMMIT
RUN echo "$RAG_CODE_COMMIT" > .build-commit

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
