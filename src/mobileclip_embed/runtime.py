"""无 PyTorch 的 MobileCLIP2-S0 模型加载与有界推理运行时。"""

from __future__ import annotations

import importlib.util
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

import numpy as np

from .jpeg import JPEGDecodeError, decode_jpeg_rgb_center_crop
from .settings import Settings
from .webp import WebPDecodeError, decode_webp_rgb_center_crop
from .worker import InferenceWorker


MODEL_IMAGE_SIZE = 256
_IMAGE_RESCALE_FACTOR = np.float32(1.0 / 255.0)
_OPENVINO_CACHE_DIR = Path("/tmp/mobileclip-openvino-cache")

logger = logging.getLogger("uvicorn.error")


class InputError(ValueError):
    """调用方传入的图片无法安全解码或不符合格式要求。"""


class Backend(Protocol):
    def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray: ...

    def prepare_image(self, image: np.ndarray) -> np.ndarray: ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise RuntimeError("模型输出了零向量")
    return vectors / norms


def prepare_image(image: np.ndarray) -> np.ndarray:
    """将 256x256 uint8 RGB HWC 图像转换为 MobileCLIP2-S0 所需的 [0, 1] NCHW float32 张量。"""
    rescaled = np.asarray(image, dtype=np.float32) * _IMAGE_RESCALE_FACTOR
    return np.ascontiguousarray(rescaled.transpose(2, 0, 1)[None, ...])


class OnnxBackend:
    def __init__(self, settings: Settings, provider: str) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("当前镜像未安装 ONNX Runtime") from error

        if provider not in ort.get_available_providers():
            raise RuntimeError(f"所需的 ONNX Runtime 执行后端不可用: {provider}")

        self.provider = provider
        self.cpu_inference_threads = settings.cpu_inference_threads
        self.image_session = self._load_session(
            ort, settings.model_path / "image_encoder.onnx"
        )
        image_input = self.image_session.get_inputs()[0]
        self.image_input_name = image_input.name
        self.image_dtype = (
            np.float16 if image_input.type == "tensor(float16)" else np.float32
        )

    def _load_session(self, ort, model_path: Path):
        if not model_path.is_file():
            raise RuntimeError(f"缺少镜像内置模型文件: {model_path}")
        session_options = ort.SessionOptions()
        if self.provider == "CPUExecutionProvider":
            session_options.intra_op_num_threads = self.cpu_inference_threads
            session_options.inter_op_num_threads = 1
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            # 关闭空闲自旋，避免低配 NAS 在单核 CPU 推理时产生多余 CPU 占用。
            session_options.add_session_config_entry(
                "session.intra_op.allow_spinning", "0"
            )
        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=[self.provider],
        )
        if session.get_providers()[0] != self.provider:
            raise RuntimeError(
                f"模型未能初始化到指定后端 {self.provider}: {session.get_providers()}"
            )
        return session

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        return prepare_image(image)

    def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
        vectors = [
            self.image_session.run(
                None,
                {self.image_input_name: pixel.astype(self.image_dtype, copy=False)},
            )[0]
            for pixel in pixels
        ]
        return _normalize(np.concatenate(vectors, axis=0))


class OpenVinoBackend:
    def __init__(self, settings: Settings) -> None:
        try:
            import openvino as ov
        except ImportError as error:
            raise RuntimeError("当前镜像未安装 OpenVINO") from error

        image_path = settings.model_path / "image_encoder.xml"
        if not image_path.is_file():
            raise RuntimeError(f"缺少镜像内置 OpenVINO 模型: {image_path}")

        core = ov.Core()
        try:
            _OPENVINO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(_OPENVINO_CACHE_DIR)})
        except Exception as error:
            logger.warning("启用 OpenVINO 编译缓存目录失败 %s: %s", _OPENVINO_CACHE_DIR, error)

        available_devices = core.available_devices
        if not any(device.startswith("GPU") for device in available_devices):
            raise RuntimeError(
                "OpenVINO GPU 设备不可用 "
                f"(已检测到设备: {available_devices})；intel 镜像需要受支持的 Intel 核显，"
                "否则请改用 cpu 镜像"
            )

        try:
            self.image_compiled = core.compile_model(str(image_path), "GPU")
        except Exception as error:
            raise RuntimeError(
                "OpenVINO GPU 模型编译失败；当前 Intel 核显或驱动不受此镜像支持，请改用 cpu 镜像"
            ) from error

        logger.info(
            "OpenVINO GPU 后端已就绪: %s (%s)",
            core.get_property("GPU", "FULL_DEVICE_NAME"),
            core.get_property("GPU", "DEVICE_ARCHITECTURE"),
        )
        self.image_request = self.image_compiled.create_infer_request()
        self.image_input = self.image_compiled.input(0)

    def prepare_image(self, image: np.ndarray) -> np.ndarray:
        return prepare_image(image)

    def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
        vectors: list[np.ndarray] = []
        for pixel in pixels:
            self.image_request.infer({self.image_input: pixel})
            vectors.append(
                np.array(self.image_request.get_output_tensor(0).data, copy=True)
            )
        return _normalize(np.concatenate(vectors, axis=0))


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def detect_backend() -> str:
    """按镜像内实际安装的运行时自动选择推理后端。"""
    if _has_module("onnxruntime"):
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
        return "cpu"
    if _has_module("openvino"):
        return "intel_gpu"
    raise RuntimeError("未检测到可用推理运行时：镜像必须安装 onnxruntime 或 openvino")


def load_backend(settings: Settings) -> tuple[str, Backend]:
    if not settings.model_path.is_dir():
        raise RuntimeError(f"镜像内置模型目录不存在: {settings.model_path}")
    backend = detect_backend()
    if backend == "intel_gpu":
        return backend, OpenVinoBackend(settings)
    provider = (
        "CUDAExecutionProvider" if backend == "cuda" else "CPUExecutionProvider"
    )
    return backend, OnnxBackend(settings, provider)


def probe_backend_dimension(backend: Backend) -> int:
    """通过空图探测图像向量输出维度。"""
    image = np.zeros((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3), dtype=np.uint8)
    pixels = backend.prepare_image(image)
    return int(backend.embed_images([pixels]).shape[1])


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._worker = InferenceWorker(settings)
        self.backend_name, self._dimension = self._worker.startup_probe()
        self._cpu_pool = ThreadPoolExecutor(max_workers=settings.cpu_concurrency)

    def embed_images(self, payloads: list[bytes]) -> np.ndarray:
        futures = {
            self._cpu_pool.submit(self._prepare_one_image, payload): index
            for index, payload in enumerate(payloads)
        }
        vectors: dict[int, np.ndarray] = {}
        for future in as_completed(futures):
            prepared = future.result()
            vectors[futures[future]] = self._worker.embed_images([prepared])
        return np.concatenate([vectors[index] for index in range(len(payloads))])

    def probe_dimension(self) -> int:
        """返回启动阶段缓存的向量维度，不唤醒空闲卸载后的子进程。"""
        return self._dimension

    def close(self) -> None:
        self._worker.close()
        self._cpu_pool.shutdown(wait=True)

    def _prepare_one_image(self, payload: bytes) -> np.ndarray:
        image = _decode_image(payload, self.settings.max_image_pixels)
        return prepare_image(image)


def _decode_image(payload: bytes, max_pixels: int) -> np.ndarray:
    if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        try:
            return decode_webp_rgb_center_crop(
                payload,
                max_pixels=max_pixels,
                width=MODEL_IMAGE_SIZE,
                height=MODEL_IMAGE_SIZE,
            )
        except WebPDecodeError as error:
            raise InputError(str(error)) from error
    if len(payload) >= 2 and payload[:2] == b"\xff\xd8":
        try:
            return decode_jpeg_rgb_center_crop(
                payload,
                max_pixels=max_pixels,
                width=MODEL_IMAGE_SIZE,
                height=MODEL_IMAGE_SIZE,
            )
        except JPEGDecodeError as error:
            raise InputError(str(error)) from error

    raise InputError("仅支持静态 WebP 与 JPEG 图片")
