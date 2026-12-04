"""静态 WebP 的原生有界中心裁方解码。"""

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
_library.sakura_webp_decode_rgb_center_crop_scaled.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_library.sakura_webp_decode_rgb_center_crop_scaled.restype = ctypes.c_int


def decode_webp_rgb_center_crop(
    payload: bytes, max_pixels: int, width: int, height: int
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
    if source_width.value * source_height.value > max_pixels:
        raise WebPDecodeError(f"图片像素数超过 {max_pixels} 上限")

    pixels = np.empty((height, width, 3), dtype=np.uint8)
    status = _library.sakura_webp_decode_rgb_center_crop_scaled(
        data,
        len(payload),
        width,
        height,
        pixels.ctypes.data,
        pixels.nbytes,
    )
    if status == -1:
        raise RuntimeError("原生 WebP 解码库 ABI 不兼容")
    if status != 0:
        raise WebPDecodeError("无效或无法读取的 WebP 图片")
    return pixels
