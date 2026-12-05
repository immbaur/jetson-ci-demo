"""Inference backends. Each takes the preprocessed [1, 3, S, S] float32 tensor and returns the
raw model output; everything around that (pre/post-processing, API) is shared."""

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np


class Backend(Protocol):
    name: str
    precision: str
    input_size: int

    def infer(self, tensor: np.ndarray) -> np.ndarray: ...

    def versions(self) -> dict[str, str]: ...


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxRuntimeCpu:
    name = "onnxruntime-cpu"
    precision = "fp32"

    def __init__(self, model: Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_size = int(inp.shape[2])
        self._ort_version = ort.__version__

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: tensor})[0]

    def versions(self) -> dict[str, str]:
        return {"onnxruntime": self._ort_version}


class TensorRT:
    """Native TensorRT on the Jetson GPU. The engine is built from the ONNX file on first start
    (FP16, takes a minute) and cached next to the other engines, keyed by model hash and
    TensorRT version."""

    name = "tensorrt"

    def __init__(self, model: Path, cache_dir: Path, fp16: bool = True):
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self.trt, self.cudart = trt, cudart
        self.precision = "fp16" if fp16 else "fp32"
        logger = trt.Logger(trt.Logger.WARNING)
        cache_dir.mkdir(parents=True, exist_ok=True)
        engine_path = cache_dir / f"{sha256(model)[:16]}_{self.precision}_trt{trt.__version__}.engine"
        if engine_path.exists():
            blob = engine_path.read_bytes()
        else:
            builder = trt.Builder(logger)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(model.read_bytes()):
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise RuntimeError("ONNX parse failed: " + "; ".join(errors))
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            if fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            blob = builder.build_serialized_network(network, config)
            if blob is None:
                raise RuntimeError("TensorRT engine build failed")
            tmp = engine_path.with_suffix(".tmp")
            tmp.write_bytes(blob)
            os.replace(tmp, engine_path)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output_name = next(n for n in names if n != self.input_name)
        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.output_shape = tuple(self.engine.get_tensor_shape(self.output_name))
        self.input_size = int(self.input_shape[2])
        self.d_in = self._malloc(int(np.prod(self.input_shape)) * 4)
        self.d_out = self._malloc(int(np.prod(self.output_shape)) * 4)
        self.context.set_tensor_address(self.input_name, self.d_in)
        self.context.set_tensor_address(self.output_name, self.d_out)
        self.stream = self._check(cudart.cudaStreamCreate())

    def _check(self, result):
        err, *rest = result
        if err != self.cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA error: {err}")
        return rest[0] if len(rest) == 1 else rest

    def _malloc(self, nbytes: int) -> int:
        return self._check(self.cudart.cudaMalloc(nbytes))

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        cudart = self.cudart
        h2d, d2h = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        out = np.empty(self.output_shape, dtype=np.float32)
        self._check(cudart.cudaMemcpyAsync(self.d_in, tensor.ctypes.data, tensor.nbytes, h2d, self.stream))
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT inference failed")
        self._check(cudart.cudaMemcpyAsync(out.ctypes.data, self.d_out, out.nbytes, d2h, self.stream))
        self._check(cudart.cudaStreamSynchronize(self.stream))
        return out

    def versions(self) -> dict[str, str]:
        err, rt = self.cudart.cudaRuntimeGetVersion()
        return {"tensorrt": self.trt.__version__, "cuda_runtime": f"{rt // 1000}.{(rt % 1000) // 10}"}


def load(name: str, model: Path, cache_dir: Path) -> Backend:
    if name == "onnxruntime-cpu":
        return OnnxRuntimeCpu(model)
    if name == "tensorrt":
        return TensorRT(model, cache_dir)
    raise ValueError(f"unknown backend {name!r} (expected onnxruntime-cpu or tensorrt)")
