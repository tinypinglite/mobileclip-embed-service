"""MobileCLIP2-S0 图像向量 HTTP 接口。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from .runtime import EmbeddingService, InputError
from .settings import Settings


MAX_ITEMS = 32


class TextEmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_ITEMS)


class EmbeddingResponse(BaseModel):
    dimension: int
    vectors: list[list[float]]


class EmbeddingSpaceResponse(BaseModel):
    space_id: str
    dimension: int
    modalities: tuple[str, str] = ("image", "text")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings.from_env()
    app.state.settings = settings
    service = await asyncio.to_thread(EmbeddingService, settings)
    app.state.service = service
    try:
        yield
    finally:
        await asyncio.to_thread(service.close)


app = FastAPI(title="MobileCLIP2-S0 Embed Service", lifespan=lifespan)


@app.get("/healthz")
def healthz(request: Request) -> dict[str, str]:
    service: EmbeddingService = request.app.state.service
    return {
        "status": "ok",
        "backend": service.backend_name,
        "text_tower": "disabled",
    }


@app.get("/v1/embedding-space", response_model=EmbeddingSpaceResponse)
def embedding_space(request: Request) -> EmbeddingSpaceResponse:
    settings: Settings = request.app.state.settings
    service: EmbeddingService = request.app.state.service
    # 继续上报 image+text 以兼容现有 SakuraMediaBE 客户端的空间校验。
    return EmbeddingSpaceResponse(
        space_id=settings.embedding_space_id,
        dimension=service.probe_dimension(),
    )


@app.post("/v1/embed/images", response_model=EmbeddingResponse)
async def embed_images(
    request: Request,
    files: list[UploadFile] = File(...),
) -> EmbeddingResponse:
    settings: Settings = request.app.state.settings
    payloads = await _read_uploads(files, settings)
    try:
        vectors = await asyncio.to_thread(request.app.state.service.embed_images, payloads)
    except InputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return EmbeddingResponse(
        dimension=int(vectors.shape[1]),
        vectors=vectors.tolist(),
    )


@app.post("/v1/embed/texts", response_model=EmbeddingResponse)
async def embed_texts(body: TextEmbeddingRequest) -> EmbeddingResponse:
    del body
    raise HTTPException(
        status_code=503,
        detail="MobileCLIP2-S0 仅提供图像向量，不支持文本向量计算",
    )


async def _read_uploads(files: list[UploadFile], settings: Settings) -> list[bytes]:
    if not 1 <= len(files) <= MAX_ITEMS:
        raise HTTPException(
            status_code=422,
            detail=f"单次请求的图片数量必须在 1 到 {MAX_ITEMS} 之间",
        )

    payloads: list[bytes] = []
    total_size = 0
    for file in files:
        payload = await file.read(settings.max_image_bytes + 1)
        if len(payload) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail="单张图片体积超过 MAX_IMAGE_BYTES 上限")
        total_size += len(payload)
        if total_size > settings.max_request_bytes:
            raise HTTPException(status_code=413, detail="请求总字节数超过 MAX_REQUEST_BYTES 上限")
        payloads.append(payload)
    return payloads
