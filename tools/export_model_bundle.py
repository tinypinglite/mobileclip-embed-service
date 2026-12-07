"""离线导出无 PyTorch 运行时所需的蒸馏版 MobileCLIP2-S0 图像编码器模型包。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


SPACE_ID = "mobileclip2-s0-joytag768-v1"
SOURCE_MODEL = "MobileCLIP2-S0 (JoyTag distilled 768d)"
IMAGE_SIZE = 256
EMBEDDING_DIM = 768


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出蒸馏版 MobileCLIP2-S0 静态 batch=1 图像编码器（ONNX 或 OpenVINO IR）。"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="本地蒸馏 PyTorch 检查点路径（例如 best.pt，导出 ONNX 时必填）。",
    )
    parser.add_argument(
        "--onnx-input",
        type=Path,
        help="已导出的 image_encoder.onnx 路径（导出 OpenVINO 时可直接转换，无需加载 PyTorch）。",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--format", choices=("onnx", "openvino"), default="onnx")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def _write_bundle_config(output_dir: Path, *, fmt: str, precision: str) -> None:
    metadata = {
        "space_id": SPACE_ID,
        "source_model": SOURCE_MODEL,
        "format": fmt,
        "precision": precision,
        "batch_size": 1,
        "image_size": IMAGE_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "preprocess": {
            "mode": "pad_square",
            "pad_rgb": [255, 255, 255],
            "interpolation": "bicubic",
            "rescale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _export_onnx(
    checkpoint_path: Path, output_onnx: Path, *, precision: str, device: str
) -> None:
    import onnx
    import open_clip
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from timm.utils import reparameterize_model

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 CUDA 导出，但当前环境 CUDA 不可用")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"蒸馏检查点文件不存在: {checkpoint_path}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    spec = ckpt["spec"]
    image_size = int(spec["image_size"])
    student_dim = int(spec["student_dim"])
    if image_size != IMAGE_SIZE:
        raise RuntimeError(f"检查点输入尺寸异常: {image_size}，期望 {IMAGE_SIZE}")
    if student_dim != EMBEDDING_DIM:
        raise RuntimeError(f"检查点输出维度异常: {student_dim}，期望 {EMBEDDING_DIM}")

    clip_model, _, _ = open_clip.create_model_and_transforms(
        str(spec["model_name"]),
        pretrained=None,
    )
    visual = clip_model.visual
    del clip_model

    class DistilledImageEncoder(nn.Module):
        def __init__(
            self,
            tower: nn.Module,
            *,
            backbone_dim: int,
            head_hidden_dim: int,
            output_dim: int,
        ) -> None:
            super().__init__()
            self.visual = tower
            self.head = nn.Sequential(
                nn.LayerNorm(backbone_dim),
                nn.Linear(backbone_dim, head_hidden_dim),
                nn.GELU(),
                nn.Linear(head_hidden_dim, output_dim),
            )

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            features = self.visual(pixel_values)
            projected = self.head(features)
            return F.normalize(projected.float(), p=2, dim=-1)

    encoder = DistilledImageEncoder(
        visual,
        backbone_dim=int(spec["backbone_dim"]),
        head_hidden_dim=int(spec["head_hidden_dim"]),
        output_dim=student_dim,
    )
    encoder.load_state_dict(ckpt["state_dict"], strict=True)
    encoder.eval()
    # 合并 FastViT/MobileOne 多分支重参数化模块，减小模型体积并加快推理。
    encoder.visual = reparameterize_model(encoder.visual)
    if precision == "fp16":
        encoder = encoder.half()
    encoder = encoder.to(device).eval()

    tensor_dtype = torch.float16 if precision == "fp16" else torch.float32
    example_input = torch.rand(
        (1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=tensor_dtype, device=device
    )

    with torch.no_grad():
        sample_output = encoder(example_input)
        if tuple(sample_output.shape) != (1, EMBEDDING_DIM):
            raise RuntimeError(f"视觉编码器输出维度异常: {tuple(sample_output.shape)}")
        if not torch.isfinite(sample_output).all():
            raise RuntimeError("视觉编码器输出包含 NaN 或 Inf")

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        encoder,
        (example_input,),
        str(output_onnx),
        input_names=("pixel_values",),
        output_names=("embeddings",),
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(output_onnx))


def _convert_onnx_to_openvino(
    onnx_path: Path, output_dir: Path, *, precision: str
) -> None:
    import openvino as ov

    output_dir.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(
        str(onnx_path),
        input=[("pixel_values", [1, 3, IMAGE_SIZE, IMAGE_SIZE])],
    )
    ov.save_model(
        ov_model,
        str(output_dir / "image_encoder.xml"),
        compress_to_fp16=(precision == "fp16"),
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.format == "onnx":
        if args.checkpoint is None:
            raise ValueError("导出 ONNX 格式时必须提供 --checkpoint")
        _export_onnx(
            args.checkpoint,
            args.output_dir / "image_encoder.onnx",
            precision=args.precision,
            device=args.device,
        )
        _write_bundle_config(args.output_dir, fmt="onnx", precision=args.precision)
        return

    if args.onnx_input is not None:
        _convert_onnx_to_openvino(
            args.onnx_input, args.output_dir, precision=args.precision
        )
    else:
        if args.checkpoint is None:
            raise ValueError("导出 OpenVINO 格式时必须提供 --onnx-input 或 --checkpoint")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_onnx = Path(temp_dir) / "image_encoder.onnx"
            _export_onnx(
                args.checkpoint,
                temp_onnx,
                precision="fp32",
                device=args.device,
            )
            _convert_onnx_to_openvino(
                temp_onnx, args.output_dir, precision=args.precision
            )
    _write_bundle_config(args.output_dir, fmt="openvino", precision=args.precision)


if __name__ == "__main__":
    main()
