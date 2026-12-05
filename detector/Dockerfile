# syntax=docker/dockerfile:1.7
# Target `cpu`: ONNX Runtime on CPU, multi-arch (SIL on GitHub runners, local development).
# The model is part of the image, so an image tag pins code and model together.
FROM python:3.12-slim AS cpu

WORKDIR /srv
COPY detector/requirements.txt detector/requirements-cpu.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-cpu.txt

# YOLOX-S official ONNX export (Apache-2.0)
ADD --checksum=sha256:c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx /models/detector.onnx

COPY detector/detector_app ./detector_app

ENV DETECTOR_BACKEND=onnxruntime-cpu DETECTOR_MODEL=/models/detector.onnx PYTHONUNBUFFERED=1
EXPOSE 8002
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"
CMD ["uvicorn", "detector_app.main:app", "--host", "0.0.0.0", "--port", "8002"]
