# K People, One Message budget dashboard. Build from the repo root:
#   docker build -f dashboard/Dockerfile -t kpeople-dashboard .
#   docker run --rm -p 8505:8505 kpeople-dashboard
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PORT=8505 IP_TIME_LIMIT=15
WORKDIR /app
COPY dashboard/requirements.txt dashboard/requirements.txt
RUN pip install -r dashboard/requirements.txt && useradd --create-home --uid 10001 app
COPY seeding seeding
COPY dashboard dashboard
RUN mkdir -p results/part2/figures && chown -R app:app /app
USER app
EXPOSE 8505
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8505/api/health', timeout=4)"
CMD ["sh", "-c", "python -m uvicorn dashboard.app:app --host 0.0.0.0 --port ${PORT} --no-server-header"]
