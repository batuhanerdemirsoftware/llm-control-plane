# Headless Chromium for the README screenshots, the demo GIF and the cover. It runs on demand (compose
# profile "media") against the local stack only, and is never published.
FROM mcr.microsoft.com/playwright/python:v1.57.0-noble@sha256:3de745b23fc4b33fccbcb3f592ee52dd5c80ce79f19f839c825ce23364e403c1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg poppler-utils \
    && rm -rf /var/lib/apt/lists/*
# Exact pin (not hash-locked, not covered by pip-audit - see SECURITY.md "Known gaps").
RUN pip install --no-cache-dir playwright==1.57.0
WORKDIR /srv
COPY . ./
USER pwuser
CMD ["python", "capture.py", "--help"]
