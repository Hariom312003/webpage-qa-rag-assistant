# Python 3.11 slim keeps the image reasonably small while still being
# new enough for modern typing syntax (list[str], X | None) used
# throughout this codebase.
FROM python:3.11-slim

WORKDIR /app

# build-essential is needed because some transitive dependencies of
# sentence-transformers/chromadb ship no pre-built wheel for every
# platform and fall back to compiling from source.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# The persisted ChromaDB directory lives outside the image so the index
# survives container restarts/rebuilds — mount it as a volume.
VOLUME ["/app/data"]

EXPOSE 8000

# Binding 0.0.0.0 *inside* the container is necessary for Docker's port
# mapping to reach the process at all — the container's network
# namespace is the actual isolation boundary here, not this bind
# address. To preserve the "localhost only" security posture described
# in README > Security, publish the port as
# `-p 127.0.0.1:8000:8000` (or the equivalent in docker-compose.yml)
# rather than `-p 8000:8000`, which would expose it on every interface.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
