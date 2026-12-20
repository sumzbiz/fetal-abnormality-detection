# FetalScan Check: the web app with the ONNX runtime (no PyTorch).
# The models are not in the image: mount a folder with classifier.onnx/.json and
# plane_check.onnx/.json at /app/models (see docker-compose.yml).

FROM node:22-slim AS ui
WORKDIR /ui
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci
COPY app/frontend/ ./
RUN npm run build -- --outDir dist

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FSC_MODEL_DIR=/app/models \
    FSC_DATA_DIR=/app/userdata \
    FSC_STATIC_DIR=/app/app/backend/static
RUN pip install --no-cache-dir "uv==0.14.*"
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv export --only-group runtime --no-emit-project --frozen --format requirements.txt -o /tmp/requirements.txt \
    && uv pip install --system --no-cache -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt
COPY app/__init__.py app/__init__.py
COPY app/backend/*.py app/backend/
COPY src/fetalscan/ fetalscan/
COPY reports/*.json reports/
COPY --from=ui /ui/dist app/backend/static
RUN useradd --create-home --uid 10001 fetalscan \
    && mkdir -p /app/models /app/userdata \
    && chown fetalscan /app/userdata
USER fetalscan
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
# 0.0.0.0 inside the container only; docker-compose publishes the port on 127.0.0.1.
CMD ["python", "-m", "uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
