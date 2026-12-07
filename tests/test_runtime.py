import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import mobileclip_embed.jpeg as jpeg
from mobileclip_embed import runtime
from mobileclip_embed.runtime import (
    MODEL_IMAGE_SIZE,
    EmbeddingService,
    InputError,
    OnnxBackend,
    OpenVinoBackend,
    _decode_image,
    prepare_image,
    probe_backend_dimension,
)
from mobileclip_embed.settings import (
    DEFAULT_CPU_CONCURRENCY,
    DEFAULT_CPU_INFERENCE_THREADS,
    DEFAULT_IDLE_UNLOAD_SECONDS,
    EMBEDDING_SPACE_ID,
    MODEL_PATH,
    Settings,
)


class _ConcurrentWorker:
    def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
        return np.zeros((len(pixels), 1), dtype=np.float32)


@pytest.mark.parametrize("backend_type", [OnnxBackend, OpenVinoBackend])
def test_prepare_image_rescales_to_unit_range_nchw_float32(backend_type: type) -> None:
    image = np.full((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3), [12, 128, 243], dtype=np.uint8)
    expected = (
        np.asarray(image, dtype=np.float32) / np.float32(255.0)
    ).transpose(2, 0, 1)[None, ...]
    backend = object.__new__(backend_type)

    actual = backend.prepare_image(image)

    assert actual.shape == (1, 3, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
    assert actual.dtype == np.float32
    assert actual.flags.c_contiguous
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_array_equal(prepare_image(image), actual)


def test_settings_fix_model_identity_and_single_core_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODEL_PATH", "/unexpected")
    monkeypatch.setenv("EMBEDDING_SPACE_ID", "unexpected")
    monkeypatch.delenv("CPU_CONCURRENCY", raising=False)
    monkeypatch.delenv("CPU_INFERENCE_THREADS", raising=False)
    monkeypatch.delenv("MAX_IMAGE_PIXELS", raising=False)
    monkeypatch.delenv("IDLE_UNLOAD_SECONDS", raising=False)

    settings = Settings.from_env()

    assert settings.model_path == MODEL_PATH
    assert settings.embedding_space_id == EMBEDDING_SPACE_ID
    assert settings.cpu_concurrency == DEFAULT_CPU_CONCURRENCY == 1
    assert settings.cpu_inference_threads == DEFAULT_CPU_INFERENCE_THREADS == 1
    assert settings.max_image_pixels == 40_000_000
    assert settings.max_image_pixels >= 8192 * 4096
    assert settings.idle_unload_seconds == DEFAULT_IDLE_UNLOAD_SECONDS


def test_settings_validate_thread_and_idle_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CPU_INFERENCE_THREADS", "2")
    monkeypatch.setenv("CPU_CONCURRENCY", "3")
    monkeypatch.setenv("IDLE_UNLOAD_SECONDS", "0")
    settings = Settings.from_env()
    assert settings.cpu_inference_threads == 2
    assert settings.cpu_concurrency == 3
    assert settings.idle_unload_seconds == 0

    monkeypatch.setenv("CPU_INFERENCE_THREADS", "0")
    with pytest.raises(ValueError, match="CPU_INFERENCE_THREADS"):
        Settings.from_env()

    monkeypatch.setenv("CPU_INFERENCE_THREADS", "1")
    monkeypatch.setenv("IDLE_UNLOAD_SECONDS", "-1")
    with pytest.raises(ValueError, match="IDLE_UNLOAD_SECONDS"):
        Settings.from_env()

    monkeypatch.setenv("IDLE_UNLOAD_SECONDS", "300")
    monkeypatch.setenv("MAX_IMAGE_BYTES", "100")
    monkeypatch.setenv("MAX_REQUEST_BYTES", "99")
    with pytest.raises(ValueError, match="MAX_REQUEST_BYTES"):
        Settings.from_env()


def test_onnx_backend_applies_single_core_session_options_only_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "image_encoder.onnx"
    model_file.write_bytes(b"placeholder")
    recorded: list[dict[str, object]] = []

    class FakeSessionOptions:
        def __init__(self) -> None:
            self.intra_op_num_threads: int | None = None
            self.inter_op_num_threads: int | None = None
            self.execution_mode: object = None
            self.config_entries: dict[str, str] = {}

        def add_session_config_entry(self, key: str, value: str) -> None:
            self.config_entries[key] = value

    class FakeSession:
        def __init__(self, path: str, sess_options: FakeSessionOptions, providers: list[str]) -> None:
            self._providers = providers
            recorded.append(
                {
                    "path": path,
                    "providers": providers,
                    "intra": sess_options.intra_op_num_threads,
                    "inter": sess_options.inter_op_num_threads,
                    "mode": sess_options.execution_mode,
                    "entries": dict(sess_options.config_entries),
                }
            )

        def get_providers(self) -> list[str]:
            return self._providers

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="pixel_values", type="tensor(float)")]

    fake_ort = SimpleNamespace(
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="SEQUENTIAL"),
        SessionOptions=FakeSessionOptions,
        InferenceSession=FakeSession,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    cpu_settings = Settings(
        model_path=tmp_path,
        embedding_space_id=EMBEDDING_SPACE_ID,
        cpu_concurrency=1,
        cpu_inference_threads=1,
        max_image_bytes=20_000_000,
        max_request_bytes=128_000_000,
        max_image_pixels=40_000_000,
    )
    OnnxBackend(cpu_settings, "CPUExecutionProvider")
    OnnxBackend(cpu_settings, "CUDAExecutionProvider")

    assert recorded[0]["providers"] == ["CPUExecutionProvider"]
    assert recorded[0]["intra"] == 1
    assert recorded[0]["inter"] == 1
    assert recorded[0]["mode"] == "SEQUENTIAL"
    assert recorded[0]["entries"] == {"session.intra_op.allow_spinning": "0"}

    assert recorded[1]["providers"] == ["CUDAExecutionProvider"]
    assert recorded[1]["intra"] is None
    assert recorded[1]["inter"] is None
    assert recorded[1]["entries"] == {}


def _fake_onnxruntime(providers: list[str]) -> SimpleNamespace:
    return SimpleNamespace(get_available_providers=lambda: providers)


def test_detect_backend_prefers_cuda_when_onnxruntime_exposes_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _fake_onnxruntime(["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    monkeypatch.setattr(runtime, "_has_module", lambda name: name == "onnxruntime")

    assert runtime.detect_backend() == "cuda"


def test_detect_backend_falls_back_to_cpu_without_cuda_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules, "onnxruntime", _fake_onnxruntime(["CPUExecutionProvider"])
    )
    monkeypatch.setattr(runtime, "_has_module", lambda name: name == "onnxruntime")

    assert runtime.detect_backend() == "cpu"


def test_detect_backend_uses_openvino_when_onnxruntime_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_has_module", lambda name: name == "openvino")

    assert runtime.detect_backend() == "intel_gpu"


def test_detect_backend_rejects_image_without_any_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runtime, "_has_module", lambda name: False)

    with pytest.raises(RuntimeError, match="onnxruntime"):
        runtime.detect_backend()


def test_decode_image_accepts_source_at_pixel_limit() -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="WEBP")

    image = _decode_image(payload.getvalue(), max_pixels=40)

    assert image.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)


def test_decode_image_rejects_source_above_pixel_limit() -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="WEBP")

    with pytest.raises(InputError, match="39"):
        _decode_image(payload.getvalue(), max_pixels=39)


def test_decode_image_rejects_unsupported_input() -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="PNG")

    with pytest.raises(InputError, match="WebP"):
        _decode_image(payload.getvalue(), max_pixels=40)


def test_decode_image_rejects_animated_webp() -> None:
    payload = BytesIO()
    frames = [Image.new("RGB", (8, 5), color) for color in ("red", "blue")]
    frames[0].save(
        payload,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=100,
    )

    with pytest.raises(InputError, match="动态 WebP"):
        _decode_image(payload.getvalue(), max_pixels=40)


@pytest.mark.parametrize("lossless", [False, True])
def test_decode_image_pads_wide_and_tall_webp_with_white(lossless: bool) -> None:
    # 宽图应上下留白，中心保持原图颜色。
    wide_payload = BytesIO()
    Image.new("RGB", (800, 200), (20, 120, 220)).save(
        wide_payload, format="WEBP", lossless=lossless
    )
    wide = _decode_image(wide_payload.getvalue(), max_pixels=160_000)
    assert wide.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
    np.testing.assert_allclose(wide[128, 128], [20, 120, 220], atol=6)
    np.testing.assert_array_equal(wide[10, 128], [255, 255, 255])
    np.testing.assert_array_equal(wide[245, 128], [255, 255, 255])

    # 竖图应左右留白，中心保持原图颜色。
    tall_payload = BytesIO()
    Image.new("RGB", (200, 800), (20, 120, 220)).save(
        tall_payload, format="WEBP", lossless=lossless
    )
    tall = _decode_image(tall_payload.getvalue(), max_pixels=160_000)
    assert tall.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
    np.testing.assert_allclose(tall[128, 128], [20, 120, 220], atol=6)
    np.testing.assert_array_equal(tall[128, 10], [255, 255, 255])
    np.testing.assert_array_equal(tall[128, 245], [255, 255, 255])


@pytest.mark.parametrize("progressive", [False, True])
def test_decode_image_pads_wide_and_tall_jpeg_with_white(progressive: bool) -> None:
    wide_payload = BytesIO()
    Image.new("RGB", (800, 200), (20, 120, 220)).save(
        wide_payload, format="JPEG", progressive=progressive, quality=95
    )
    wide = _decode_image(wide_payload.getvalue(), max_pixels=160_000)
    assert wide.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
    np.testing.assert_allclose(wide[128, 128], [20, 120, 220], atol=6)
    np.testing.assert_array_equal(wide[10, 128], [255, 255, 255])
    np.testing.assert_array_equal(wide[245, 128], [255, 255, 255])

    tall_payload = BytesIO()
    Image.new("RGB", (200, 800), (20, 120, 220)).save(
        tall_payload, format="JPEG", progressive=progressive, quality=95
    )
    tall = _decode_image(tall_payload.getvalue(), max_pixels=160_000)
    assert tall.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
    np.testing.assert_allclose(tall[128, 128], [20, 120, 220], atol=6)
    np.testing.assert_array_equal(tall[128, 10], [255, 255, 255])
    np.testing.assert_array_equal(tall[128, 245], [255, 255, 255])


def test_decode_image_keeps_square_images_without_white_borders() -> None:
    for fmt in ("WEBP", "JPEG"):
        payload = BytesIO()
        Image.new("RGB", (400, 400), (20, 120, 220)).save(payload, format=fmt)
        image = _decode_image(payload.getvalue(), max_pixels=160_000)
        assert image.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
        np.testing.assert_allclose(image[0, 0], [20, 120, 220], atol=6)
        np.testing.assert_allclose(image[255, 255], [20, 120, 220], atol=6)


def test_decode_image_bounds_jpeg_intermediate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = BytesIO()
    Image.new("RGB", (2_000, 2_000), (12, 34, 56)).save(payload, format="JPEG")
    original_fromarray = jpeg.Image.fromarray
    observed: dict[str, tuple[int, ...]] = {}

    def record_intermediate(pixels: np.ndarray) -> Image.Image:
        observed["shape"] = pixels.shape
        return original_fromarray(pixels)

    monkeypatch.setattr(jpeg.Image, "fromarray", record_intermediate)

    image = _decode_image(payload.getvalue(), max_pixels=4_000_000)

    assert image.shape == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)
    intermediate_shape = observed["shape"]
    assert intermediate_shape[0] * intermediate_shape[1] <= jpeg.MAX_JPEG_DECODE_PIXELS


def test_decode_image_rejects_jpeg_above_pixel_limit() -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="JPEG")

    with pytest.raises(InputError, match="39"):
        _decode_image(payload.getvalue(), max_pixels=39)


def test_decode_image_bounds_progressive_jpeg_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="JPEG", progressive=True)
    monkeypatch.setattr(jpeg, "MAX_PROGRESSIVE_JPEG_PIXELS", 39)

    with pytest.raises(InputError, match="39"):
        _decode_image(payload.getvalue(), max_pixels=40)


def test_image_preparation_honors_cpu_concurrency() -> None:
    payload = BytesIO()
    Image.new("RGB", (8, 5), (0, 0, 0)).save(payload, format="WEBP")
    barrier = Barrier(2)
    service = object.__new__(EmbeddingService)
    service.settings = SimpleNamespace(max_image_pixels=40)
    service._worker = _ConcurrentWorker()
    service._cpu_pool = ThreadPoolExecutor(max_workers=2)

    def prepare(data: bytes) -> np.ndarray:
        barrier.wait(timeout=2)
        return prepare_image(_decode_image(data, max_pixels=40))

    service._prepare_one_image = prepare

    try:
        result = service.embed_images([payload.getvalue(), payload.getvalue()])
    finally:
        service._cpu_pool.shutdown()

    assert result.shape == (2, 1)


def test_image_embedding_pipelines_preparation_and_preserves_input_order() -> None:
    first_started = Event()
    second_inferred = Event()
    inference_order: list[int] = []

    class PipelineWorker:
        def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
            value = int(pixels[0][0, 0, 0, 0])
            inference_order.append(value)
            if value == 2:
                second_inferred.set()
            return np.array([[value]], dtype=np.float32)

    def prepare(payload: bytes) -> np.ndarray:
        if payload == b"first":
            first_started.set()
            assert second_inferred.wait(timeout=2)
            value = 1
        else:
            assert first_started.wait(timeout=2)
            value = 2
        return np.full((1, 1, 1, 1), value, dtype=np.float32)

    service = object.__new__(EmbeddingService)
    service._worker = PipelineWorker()
    service._cpu_pool = ThreadPoolExecutor(max_workers=2)
    service._prepare_one_image = prepare

    try:
        result = service.embed_images([b"first", b"second"])
    finally:
        service._cpu_pool.shutdown()

    assert inference_order == [2, 1]
    np.testing.assert_array_equal(result, np.array([[1], [2]], dtype=np.float32))


def test_dimension_probe_uses_model_image_size() -> None:
    prepared_shapes: list[tuple[int, ...]] = []

    class ProbeBackend:
        def prepare_image(self, image: np.ndarray) -> np.ndarray:
            prepared_shapes.append(image.shape)
            return np.zeros((1, 3, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), dtype=np.float32)

        def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
            return np.zeros((len(pixels), 768), dtype=np.float32)

    assert probe_backend_dimension(ProbeBackend()) == 768
    assert prepared_shapes == [(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)]


def test_service_probe_dimension_returns_cached_value_without_waking_worker() -> None:
    class FailingWorker:
        def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
            raise AssertionError("probe_dimension 不应唤醒推理子进程")

    service = object.__new__(EmbeddingService)
    service._worker = FailingWorker()
    service._dimension = 768

    assert service.probe_dimension() == 768
