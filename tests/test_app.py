import numpy as np
import pytest
from fastapi.testclient import TestClient

from mobileclip_embed import app as app_module
from mobileclip_embed.runtime import InputError
from mobileclip_embed.settings import EMBEDDING_SPACE_ID, Settings


class _FakeService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend_name = "cpu"
        self.closed = False

    def probe_dimension(self) -> int:
        return 512

    def embed_images(self, payloads: list[bytes]) -> np.ndarray:
        for payload in payloads:
            if payload == b"bad":
                raise InputError("仅支持静态 WebP 与 JPEG 图片")
        return np.full((len(payloads), 512), 0.25, dtype=np.float32)

    def close(self) -> None:
        self.closed = True


def test_http_endpoints_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "EmbeddingService", _FakeService)

    with TestClient(app_module.app) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "backend": "cpu",
            "text_tower": "disabled",
        }

        space = client.get("/v1/embedding-space")
        assert space.status_code == 200
        assert space.json() == {
            "space_id": EMBEDDING_SPACE_ID,
            "dimension": 512,
            "modalities": ["image", "text"],
        }

        embed = client.post(
            "/v1/embed/images",
            files=[
                ("files", ("a.webp", b"img-a", "image/webp")),
                ("files", ("b.webp", b"img-b", "image/webp")),
            ],
        )
        assert embed.status_code == 200
        body = embed.json()
        assert body["dimension"] == 512
        assert len(body["vectors"]) == 2
        assert len(body["vectors"][0]) == 512

        bad = client.post(
            "/v1/embed/images",
            files=[("files", ("bad.png", b"bad", "image/png"))],
        )
        assert bad.status_code == 422

        texts = client.post("/v1/embed/texts", json={"texts": ["hello"]})
        assert texts.status_code == 503


def test_http_upload_size_and_count_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "EmbeddingService", _FakeService)
    monkeypatch.setenv("MAX_IMAGE_BYTES", "10")
    monkeypatch.setenv("MAX_REQUEST_BYTES", "15")

    with TestClient(app_module.app) as client:
        too_large = client.post(
            "/v1/embed/images",
            files=[("files", ("big.webp", b"x" * 11, "image/webp"))],
        )
        assert too_large.status_code == 413

        total_too_large = client.post(
            "/v1/embed/images",
            files=[
                ("files", ("a.webp", b"x" * 8, "image/webp")),
                ("files", ("b.webp", b"x" * 8, "image/webp")),
            ],
        )
        assert total_too_large.status_code == 413

        too_many = client.post(
            "/v1/embed/images",
            files=[
                ("files", (f"{idx}.webp", b"x", "image/webp"))
                for idx in range(app_module.MAX_ITEMS + 1)
            ],
        )
        assert too_many.status_code == 422
