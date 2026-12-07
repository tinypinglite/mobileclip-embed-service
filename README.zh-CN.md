# SakuraMedia MobileCLIP2-S0 Embedding Service

简体中文 | [English](./README.md)

为 SakuraMedia 以图搜图提供轻量化的 JoyTag 蒸馏版 Apple MobileCLIP2-S0 图像向量服务。镜像内已包含预先导出的模型和运行时：启动时不下载模型、不挂载模型目录，也不包含 PyTorch。

服务固定使用 `mobileclip2-s0-joytag768-v1` 向量空间，返回 L2 归一化的 768 维向量。请勿试图替换模型文件；更换模型或向量空间后，SakuraMedia 中已有的图片搜索索引不能继续混用。

本服务仅提供图像向量（无文本塔）。为兼容既有 SakuraMedia 客户端，`GET /v1/embedding-space` 仍上报 `["image", "text"]`，`POST /v1/embed/texts` 返回 HTTP 503。

图片接口接受静态 WebP 与 JPEG（`.jpg`/`.jpeg`），按文件内容识别，不依赖上传文件名。服务默认允许最高 4000 万像素的源图片（渐进式 JPEG 额外限制为 1000 万像素、32 个扫描）。WebP 通过 libwebp 原生等比缩放到 256 内并居中白边补方，JPEG 通过 libjpeg-turbo 按 DCT 降采样到最多 100 万像素后再双三次等比缩放到 256 内并居中白边补方，最后映射到 `[0, 1]` 浮点张量，与蒸馏训练预处理保持一致。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CPU_CONCURRENCY` | `1` | 图片 CPU 解码与预处理并发数。 |
| `CPU_INFERENCE_THREADS` | `1` | 纯 CPU 推理时 ONNX Runtime 使用的线程数（默认单核，避免低配 NAS 跑满全核；CUDA 与 Intel 核显镜像忽略该项）。 |
| `IDLE_UNLOAD_SECONDS` | `300` | 推理子进程空闲多少秒后自动退出以释放模型与运行时内存（含显存），下次收到向量请求时自动重新拉起。设为 `0` 可关闭自动卸载、保持常驻。 |
| `MAX_IMAGE_PIXELS` | `40000000` | 源图片像素准入上限。 |
| `MAX_IMAGE_BYTES` | `20000000` | 单张图片字节上限。 |
| `MAX_REQUEST_BYTES` | `128000000` | 单个请求的总字节上限，不能小于 `MAX_IMAGE_BYTES`。 |

服务启动时按镜像内实际安装的推理运行时自动选择后端：装有 onnxruntime 时使用 CUDA（可用时）或 CPU，装有 OpenVINO 时使用 Intel 核显。

## 镜像选择

| 镜像 | 平台 | 用途 |
| --- | --- | --- |
| `tinyping/mobileclip-embed-service:cpu` | Linux amd64、arm64 | 纯 CPU，兼容无 AVX/AVX2 的老旧 x86_64 处理器及 ARM64 设备，默认单核推理。 |
| `tinyping/mobileclip-embed-service:intel` | Linux amd64 | Intel 核显。使用 OpenVINO，需将 `/dev/dri` 传入容器。支持 Gen9 及以上的 Intel 核显（HD 500/600、UHD 600/605、UHD、Iris Xe、Arc 等）。 |
| `tinyping/mobileclip-embed-service:cuda` | Linux amd64 | NVIDIA 显卡。使用 CUDA，需要 NVIDIA Container Toolkit。 |

`intel` 镜像不会回退到 CPU：核显或驱动不受支持时（例如 HD 400 及更早的核显、AMD 核显、未传入 `/dev/dri`），服务会直接启动失败并在日志中说明原因，此时请改用 `cpu` 镜像。

## License

本项目采用 [PolyForm Noncommercial License 1.0.0](./LICENSE)，仅允许非商业用途。

Copyright (C) 2026 tinypinglite
