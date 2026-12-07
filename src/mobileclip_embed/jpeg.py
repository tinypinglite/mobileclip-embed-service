"""JPEG 的原生有界 DCT 降采样与白边补方解码。"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
from PIL import Image


# 渐进式 JPEG 需在渲染前保留完整系数缓冲，对其像素和扫描数做独立内存边界限制。
MAX_PROGRESSIVE_JPEG_PIXELS = 10_000_000
MAX_PROGRESSIVE_JPEG_SCANS = 32
MAX_JPEG_DECODE_PIXELS = 1_000_000

_STATUS_SCAN_LIMIT = 2
_STATUS_OUTPUT_LIMIT = 3


class JPEGDecodeError(ValueError):
    """输入数据无法按受支持的 JPEG 格式解码。"""


_library_path = Path(__file__).with_name("_jpeg_decode.so")
try:
    _library = ctypes.CDLL(str(_library_path))
except OSError as error:
    raise RuntimeError(f"原生 JPEG 解码库不可用: {_library_path}") from error

_library.sakura_jpeg_get_features.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
]
_library.sakura_jpeg_get_features.restype = ctypes.c_int
_library.sakura_jpeg_decode_rgb_scaled.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_library.sakura_jpeg_decode_rgb_scaled.restype = ctypes.c_int


def _fit_square_size(width: int, height: int, target_size: int) -> tuple[int, int]:
    if width >= height:
        return target_size, max(1, min(target_size, round(height * target_size / width)))
    return max(1, min(target_size, round(width * target_size / height))), target_size


def decode_jpeg_rgb_pad_square(
    payload: bytes, max_pixels: int, size: int
) -> np.ndarray:
    if len(payload) < 2 or payload[:2] != b"\xff\xd8":
        raise JPEGDecodeError("仅支持 JPEG 格式图片")

    data = ctypes.c_char_p(payload)
    source_width = ctypes.c_int()
    source_height = ctypes.c_int()
    decoded_width = ctypes.c_int()
    decoded_height = ctypes.c_int()
    is_progressive = ctypes.c_int()
    status = _library.sakura_jpeg_get_features(
        data,
        len(payload),
        MAX_PROGRESSIVE_JPEG_SCANS,
        MAX_JPEG_DECODE_PIXELS,
        ctypes.byref(source_width),
        ctypes.byref(source_height),
        ctypes.byref(decoded_width),
        ctypes.byref(decoded_height),
        ctypes.byref(is_progressive),
    )
    if status == _STATUS_SCAN_LIMIT:
        raise JPEGDecodeError(f"渐进式 JPEG 扫描次数超过 {MAX_PROGRESSIVE_JPEG_SCANS} 上限")
    if status == _STATUS_OUTPUT_LIMIT:
        raise JPEGDecodeError("JPEG 尺寸无法安全缩放")
    if status != 0:
        raise JPEGDecodeError("无效或无法读取的 JPEG 图片")

    source_pixels = source_width.value * source_height.value
    if source_pixels > max_pixels:
        raise JPEGDecodeError(f"图片像素数超过 {max_pixels} 上限")
    if is_progressive.value and source_pixels > MAX_PROGRESSIVE_JPEG_PIXELS:
        raise JPEGDecodeError(
            f"渐进式 JPEG 像素数超过 {MAX_PROGRESSIVE_JPEG_PIXELS} 内存安全上限"
        )

    pixels = np.empty(
        (decoded_height.value, decoded_width.value, 3), dtype=np.uint8
    )
    status = _library.sakura_jpeg_decode_rgb_scaled(
        data,
        len(payload),
        decoded_width.value,
        decoded_height.value,
        pixels.ctypes.data,
        pixels.nbytes,
    )
    if status != 0:
        raise JPEGDecodeError("无效或无法读取的 JPEG 图片")

    image = Image.fromarray(pixels)
    scaled_w, scaled_h = _fit_square_size(*image.size, size)
    if image.size != (scaled_w, scaled_h):
        image = image.resize((scaled_w, scaled_h), Image.Resampling.BICUBIC)
    if scaled_w == size and scaled_h == size:
        return np.asarray(image, dtype=np.uint8)

    # 先等比缩放到 256 内再白边居中补方，与蒸馏训练预处理一致且避免极端细长图分配超大中间图。
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    pad_left = (size - scaled_w) // 2
    pad_top = (size - scaled_h) // 2
    canvas.paste(image, (pad_left, pad_top))
    return np.asarray(canvas, dtype=np.uint8)
