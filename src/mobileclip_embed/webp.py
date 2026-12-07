"""静态 WebP 的原生有界等比缩放与白边补方解码。"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np


class WebPDecodeError(ValueError):
    """输入数据无法按受支持的静态 WebP 格式解码。"""


_library_path = Path(__file__).with_name("_webp_decode.so")
try:
    _library = ctypes.CDLL(str(_library_path))
except OSError as error:
    raise RuntimeError(f"原生 WebP 解码库不可用: {_library_path}") from error

_library.sakura_webp_get_features.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
]
_library.sakura_webp_get_features.restype = ctypes.c_int
_library.sakura_webp_decode_rgb_scaled.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_library.sakura_webp_decode_rgb_scaled.restype = ctypes.c_int


def _fit_square_size(width: int, height: int, target_size: int) -> tuple[int, int]:
    if width >= height:
        return target_size, max(1, min(target_size, round(height * target_size / width)))
    return max(1, min(target_size, round(width * target_size / height))), target_size


def decode_webp_rgb_pad_square(
    payload: bytes, max_pixels: int, size: int
) -> np.ndarray:
    if len(payload) < 12 or payload[:4] != b"RIFF" or payload[8:12] != b"WEBP":
        raise WebPDecodeError("仅支持 WebP 格式图片")

    data = ctypes.c_char_p(payload)
    source_width = ctypes.c_int()
    source_height = ctypes.c_int()
    has_animation = ctypes.c_int()
    status = _library.sakura_webp_get_features(
        data,
        len(payload),
        ctypes.byref(source_width),
        ctypes.byref(source_height),
        ctypes.byref(has_animation),
    )
    if status != 0:
        raise WebPDecodeError("无效或无法读取的 WebP 图片")
    if has_animation.value:
        raise WebPDecodeError("不支持动态 WebP 图片")
    if source_width.value < 1 or source_height.value < 1:
        raise WebPDecodeError("无效或无法读取的 WebP 图片")
    if source_width.value * source_height.value > max_pixels:
        raise WebPDecodeError(f"图片像素数超过 {max_pixels} 上限")

    scaled_w, scaled_h = _fit_square_size(
        source_width.value, source_height.value, size
    )
    pixels = np.empty((scaled_h, scaled_w, 3), dtype=np.uint8)
    status = _library.sakura_webp_decode_rgb_scaled(
        data,
        len(payload),
        scaled_w,
        scaled_h,
        pixels.ctypes.data,
        pixels.nbytes,
    )
    if status == -1:
        raise RuntimeError("原生 WebP 解码库 ABI 不兼容")
    if status != 0:
        raise WebPDecodeError("无效或无法读取的 WebP 图片")

    if scaled_w == size and scaled_h == size:
        return pixels

    # 与蒸馏训练预处理一致：按长边等比缩放并居中贴到白色方图画布上。
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    pad_top = (size - scaled_h) // 2
    pad_left = (size - scaled_w) // 2
    canvas[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w] = pixels
    return canvas
