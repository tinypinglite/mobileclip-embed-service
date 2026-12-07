"""基于环境变量的服务配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


MODEL_PATH = Path("/opt/mobileclip")
EMBEDDING_SPACE_ID = "mobileclip2-s0-joytag768-v1"
DEFAULT_CPU_CONCURRENCY = 1
DEFAULT_CPU_INFERENCE_THREADS = 1
DEFAULT_IDLE_UNLOAD_SECONDS = 300


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} 必须大于等于 1")
    return value


def _non_negative_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} 必须大于等于 0")
    return value


@dataclass(frozen=True)
class Settings:
    model_path: Path
    embedding_space_id: str
    cpu_concurrency: int
    cpu_inference_threads: int
    max_image_bytes: int
    max_request_bytes: int
    max_image_pixels: int
    idle_unload_seconds: int = DEFAULT_IDLE_UNLOAD_SECONDS

    @classmethod
    def from_env(cls) -> "Settings":
        max_image_bytes = _positive_int("MAX_IMAGE_BYTES", 20_000_000)
        max_request_bytes = _positive_int("MAX_REQUEST_BYTES", 128_000_000)
        if max_request_bytes < max_image_bytes:
            raise ValueError("MAX_REQUEST_BYTES 不能小于 MAX_IMAGE_BYTES")

        return cls(
            model_path=MODEL_PATH,
            embedding_space_id=EMBEDDING_SPACE_ID,
            cpu_concurrency=_positive_int("CPU_CONCURRENCY", DEFAULT_CPU_CONCURRENCY),
            cpu_inference_threads=_positive_int(
                "CPU_INFERENCE_THREADS", DEFAULT_CPU_INFERENCE_THREADS
            ),
            max_image_bytes=max_image_bytes,
            max_request_bytes=max_request_bytes,
            # 源图片像素准入上限，防止异常大图耗尽解码内存，并非模型输入尺寸。
            max_image_pixels=_positive_int("MAX_IMAGE_PIXELS", 40_000_000),
            idle_unload_seconds=_non_negative_int(
                "IDLE_UNLOAD_SECONDS", DEFAULT_IDLE_UNLOAD_SECONDS
            ),
        )
