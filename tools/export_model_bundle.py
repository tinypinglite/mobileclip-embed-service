"""离线导出无 PyTorch 运行时所需的 MobileCLIP2-S0 图像编码器模型包。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


SPACE_ID = "mobileclip2-s0-v1"
SOURCE_MODEL = "timm/MobileCLIP2-S0-OpenCLIP"
IMAGE_SIZE = 256
EMBEDDING_DIM = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出 MobileCLIP2-S0 静态 batch=1 图像编码器（ONNX 或 OpenVINO IR）。"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="本地 MobileCLIP2-S0-OpenCLIP 权重目录（导出 ONNX 时必填）。",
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
            "mode": "center_crop",
            "interpolation": "bilinear",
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
    model_path: Path, output_onnx: Path, *, precision: str, device: str
) -> None:
    import onnx
    import open_clip
    import torch
    from timm.utils import reparameterize_model

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 CUDA 导出，但当前环境 CUDA 不可用")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model, _, _ = open_clip.create_model_and_transforms(
        f"local-dir:{model_path.resolve()}"
    )
    model.eval()
    # 合并 FastViT/MobileOne 多分支重参数化模块，显著减小模型体积并加快推理。
    model = reparameterize_model(model)
    visual = model.visual.eval()
    if precision == "fp16":
        visual = visual.half()
    visual = visual.to(device)

    class ImageTower(torch.nn.Module):
        def __init__(self, tower: torch.nn.Module) -> None:
            super().__init__()
            self.tower = tower

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.tower(pixel_values)

    tensor_dtype = torch.float16 if precision == "fp16" else torch.float32
    example_input = torch.zeros(
        (1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=tensor_dtype, device=device
    )

    with torch.no_grad():
        sample_output = ImageTower(visual)(example_input)
        if tuple(sample_output.shape) != (1, EMBEDDING_DIM):
            raise RuntimeError(f"视觉编码器输出维度异常: {tuple(sample_output.shape)}")

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        ImageTower(visual),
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
        if args.model_path is None:
            raise ValueError("导出 ONNX 格式时必须提供 --model-path")
        _export_onnx(
            args.model_path,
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
        if args.model_path is None:
            raise ValueError("导出 OpenVINO 格式时必须提供 --onnx-input 或 --model-path")
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_onnx = Path(temp_dir) / "image_encoder.onnx"
            _export_onnx(
                args.model_path,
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
