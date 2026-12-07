# SakuraMedia MobileCLIP2-S0 Embedding Service

[简体中文](./README.zh-CN.md) | English

Provides lightweight JoyTag-distilled Apple MobileCLIP2-S0 image embeddings for SakuraMedia image search. The image bundles pre-exported models and runtimes: it does not download models at startup, mount a model directory, or include PyTorch.

The service is fixed to the `mobileclip2-s0-joytag768-v1` embedding space and returns L2-normalized 768-dimensional vectors. Do not try to replace the model files. After changing the model or embedding space, existing image search indexes in SakuraMedia cannot be mixed with the new embeddings.

This service provides image embeddings only (no text tower). To stay compatible with existing SakuraMedia clients, `GET /v1/embedding-space` continues to report `["image", "text"]`, while `POST /v1/embed/texts` returns HTTP 503.

The image endpoint accepts static WebP and JPEG (`.jpg`/`.jpeg`) and detects the format from file contents rather than the uploaded filename. By default, the service accepts source images up to 40 megapixels (progressive JPEG is bounded to 10 megapixels and 32 scans). Both WebP and JPEG are resized proportionally to fit inside 256×256 with bounded memory and centered on a white 256×256 square canvas, then scaled to `[0, 1]` float32 tensors matching distilled MobileCLIP2-S0 preprocessing.

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `CPU_CONCURRENCY` | `1` | Number of concurrent image CPU decoding/preprocessing workers. |
| `CPU_INFERENCE_THREADS` | `1` | Number of CPU threads used by ONNX Runtime during pure-CPU inference (defaults to single-core to avoid saturating low-power NAS CPUs; ignored on CUDA and Intel GPU). |
| `IDLE_UNLOAD_SECONDS` | `300` | Seconds of inactivity before the isolated inference worker subprocess exits to release model and runtime memory (RAM and VRAM). The worker restarts automatically on the next request. Set to `0` to keep the worker resident. |
| `MAX_IMAGE_PIXELS` | `40000000` | Source image pixel admission limit. |
| `MAX_IMAGE_BYTES` | `20000000` | Per-image byte limit. |
| `MAX_REQUEST_BYTES` | `128000000` | Total request byte limit; must not be less than `MAX_IMAGE_BYTES`. |

At startup, the service automatically selects a backend based on the inference runtime actually installed in the image: with onnxruntime, it uses CUDA when available or CPU; with OpenVINO, it uses an Intel integrated GPU.

## Image variants

| Image | Platform | Purpose |
| --- | --- | --- |
| `tinyping/mobileclip-embed-service:cpu` | Linux amd64, arm64 | CPU only (including older x86_64 CPUs without AVX/AVX2 and ARM64 devices). Defaults to single-core inference (`CPU_INFERENCE_THREADS=1`). |
| `tinyping/mobileclip-embed-service:intel` | Linux amd64 | Intel integrated GPU. Uses OpenVINO and requires `/dev/dri` to be passed into the container. Supports Gen9 and newer Intel integrated GPUs (HD 500/600, UHD 600/605, UHD, Iris Xe, Arc, etc.). |
| `tinyping/mobileclip-embed-service:cuda` | Linux amd64 | NVIDIA GPUs. Uses CUDA and requires the NVIDIA Container Toolkit. |

The `intel` image does not fall back to CPU: if the integrated GPU or driver is unsupported or `/dev/dri` is not passed in, the service fails to start and explains why in the logs; use the `cpu` image instead.

## License

This project is licensed under the [PolyForm Noncommercial License 1.0.0](./LICENSE); non-commercial use only.

Copyright (C) 2026 tinypinglite
