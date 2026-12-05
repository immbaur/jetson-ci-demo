# syntax=docker/dockerfile:1.7
# Same image in every stage; CAMERA_MODE selects replay (SIL, HIL) or live (system test).
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libv4l-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY camera/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY camera/camera_app ./camera_app

ENV CAMERA_MODE=replay CAMERA_REPLAY_DIR=/data/images PYTHONUNBUFFERED=1
EXPOSE 8001
HEALTHCHECK --interval=5s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"
CMD ["uvicorn", "camera_app.main:app", "--host", "0.0.0.0", "--port", "8001"]
