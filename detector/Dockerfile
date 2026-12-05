# syntax=docker/dockerfile:1.7
# Two targets from one file, sharing code and model:
#   cpu       ONNX Runtime on CPU, multi-arch (SIL on GitHub runners, local development)
#   tensorrt  native TensorRT on the Jetson GPU (HIL). TensorRT comes from NVIDIA's pip wheels,
#             the GPU driver is injected at run time by the NVIDIA container runtime.
# The model is part of the image, so an image tag pins code and model together.
FROM python:3.12-slim AS base
WORKDIR /srv
COPY detector/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# YOLOX-S official ONNX export (Apache-2.0)
ADD --checksum=sha256:c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx /models/detector.onnx
ENV DETECTOR_MODEL=/models/detector.onnx PYTHONUNBUFFERED=1
EXPOSE 8002
CMD ["uvicorn", "detector_app.main:app", "--host", "0.0.0.0", "--port", "8002"]

FROM base AS cpu
COPY detector/requirements-cpu.txt ./
RUN pip install --no-cache-dir -r requirements-cpu.txt
COPY detector/detector_app ./detector_app
ENV DETECTOR_BACKEND=onnxruntime-cpu
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

FROM base AS tensorrt
COPY detector/requirements-tensorrt.txt ./
RUN pip install --no-cache-dir -r requirements-tensorrt.txt
COPY detector/detector_app ./detector_app
ENV DETECTOR_BACKEND=tensorrt DETECTOR_ENGINE_CACHE=/cache \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
# First start builds the TensorRT engine (minutes); later starts load it from /cache.
HEALTHCHECK --interval=5s --timeout=3s --start-period=900s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"
