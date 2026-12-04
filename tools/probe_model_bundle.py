"""无 PyTorch 验证导出的 MobileCLIP2-S0 静态 batch=1 模型包。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EXPECTED_DIM = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="校验 MobileCLIP2-S0 ONNX 或 OpenVINO 模型包输出维度与数值稳定性。"
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument(
        "--provider",
        choices=("cpu", "cuda", "intel_gpu", "openvino_cpu"),
        required=True,
    )
    parser.add_argument("--cpu-threads", type=int, default=1)
    return parser.parse_args()


def _validate_output(output: np.ndarray) -> list[int]:
    if output.shape != (1, EXPECTED_DIM):
        raise RuntimeError(f"模型输出维度异常: {output.shape}，期望 (1, {EXPECTED_DIM})")
    if not np.isfinite(output).all():
        raise RuntimeError("模型输出包含 NaN 或 Inf")
    return [int(value) for value in output.shape]


def _probe_onnx(model_path: Path, *, provider_name: str, cpu_threads: int) -> dict[str, object]:
    import onnxruntime as ort

    if provider_name not in ort.get_available_providers():
        raise RuntimeError(f"所需的 ONNX Runtime 执行后端不可用: {provider_name}")

    options = ort.SessionOptions()
    if provider_name == "CPUExecutionProvider":
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    session = ort.InferenceSession(
        str(model_path / "image_encoder.onnx"),
        sess_options=options,
        providers=[provider_name],
    )
    image_input = session.get_inputs()[0]
    input_shape = [int(dim) for dim in image_input.shape]
    input_dtype = np.float16 if image_input.type == "tensor(float16)" else np.float32
    output = session.run(
        None, {image_input.name: np.zeros(input_shape, dtype=input_dtype)}
    )[0]
    return {
        "provider": provider_name,
        "input_shape": input_shape,
        "input_dtype": str(input_dtype.__name__),
        "output_shape": _validate_output(output),
    }


def _probe_openvino(model_path: Path, *, device: str) -> dict[str, object]:
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(str(model_path / "image_encoder.xml"), device)
    request = compiled.create_infer_request()
    input_port = compiled.input(0)
    input_shape = [int(dim) for dim in input_port.shape]
    request.infer({input_port: np.zeros(input_shape, dtype=np.float32)})
    output = np.array(request.get_output_tensor(0).data, copy=True)
    return {
        "provider": f"openvino:{device}",
        "input_shape": input_shape,
        "input_dtype": "float32",
        "output_shape": _validate_output(output),
    }


def main() -> None:
    args = parse_args()
    if args.provider in ("cpu", "cuda"):
        provider_name = (
            "CUDAExecutionProvider" if args.provider == "cuda" else "CPUExecutionProvider"
        )
        result = _probe_onnx(
            args.model_path,
            provider_name=provider_name,
            cpu_threads=args.cpu_threads,
        )
    else:
        device = "GPU" if args.provider == "intel_gpu" else "CPU"
        result = _probe_openvino(args.model_path, device=device)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
