FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg \
      libegl1 \
      libgl1 \
      libgles2 \
      libosmesa6 \
      libgl1-mesa-dri \
      mesa-va-drivers \
      vainfo \
      pciutils \
      iproute2 \
      fonts-dejavu-core \
    && if [ "$(dpkg --print-architecture)" = "amd64" ]; then \
         apt-get install -y --no-install-recommends intel-media-va-driver || true; \
       fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir . \
    && chmod +x /app/docker/entrypoint.sh /app/*.sh

ENTRYPOINT ["/app/docker/entrypoint.sh"]
