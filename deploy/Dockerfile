# DataFlow AI Phase 31: compatible container runtime.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
ARG APP=api
COPY deploy/requirements-container.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY src/ ./src/
# Models and historical data are mounted read-only at runtime; never bake private data into images.
RUN python -m compileall -q api dashboard src
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
