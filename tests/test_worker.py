import os
import subprocess
import sys
import time
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import pytest

from mobileclip_embed.settings import EMBEDDING_SPACE_ID, Settings
from mobileclip_embed.worker import InferenceWorker, _configure_cpu_thread_env


def _make_settings(
    *, idle_unload_seconds: int, cpu_inference_threads: int = 1
) -> Settings:
    return Settings(
        model_path=Path("/opt/mobileclip"),
        embedding_space_id=EMBEDDING_SPACE_ID,
        cpu_concurrency=1,
        cpu_inference_threads=cpu_inference_threads,
        max_image_bytes=20_000_000,
        max_request_bytes=128_000_000,
        max_image_pixels=40_000_000,
        idle_unload_seconds=idle_unload_seconds,
    )


def _fake_worker_main(settings: Settings, conn: Connection) -> None:
    del settings
    pid = float(os.getpid())
    conn.send(("ready", {"backend_name": "fake_cpu", "dimension": 512}))
    try:
        while True:
            try:
                command, payload = conn.recv()
            except EOFError:
                break
            if command == "shutdown":
                break
            if command == "embed_images":
                result = np.full((len(payload), 2), pid, dtype=np.float32)
                conn.send(("ok", result))
            else:
                conn.send(("error", "RuntimeError", f"unknown command: {command}"))
    finally:
        conn.close()


def _failing_worker_main(settings: Settings, conn: Connection) -> None:
    del settings
    conn.send(("error", "RuntimeError", "simulated driver failure"))
    conn.close()


def _wait_until(predicate, *, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_configure_cpu_thread_env_sets_math_library_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        monkeypatch.delenv(env_name, raising=False)

    _configure_cpu_thread_env(
        _make_settings(idle_unload_seconds=300, cpu_inference_threads=1)
    )

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "1"


def test_worker_unloads_after_startup_probe_and_after_idle_timeout() -> None:
    worker = InferenceWorker(
        _make_settings(idle_unload_seconds=1),
        worker_target=_fake_worker_main,
    )
    try:
        backend_name, dimension = worker.startup_probe()
        assert backend_name == "fake_cpu"
        assert dimension == 512
        assert not worker.is_running

        pixel = np.zeros((1, 3, 256, 256), dtype=np.float32)
        first = worker.embed_images([pixel])
        assert worker.is_running
        first_pid = first[0, 0]

        second = worker.embed_images([pixel])
        assert second[0, 0] == first_pid

        assert _wait_until(lambda: not worker.is_running, timeout=4.0)

        third = worker.embed_images([pixel])
        assert worker.is_running
        assert third[0, 0] != first_pid
    finally:
        worker.close()
        assert not worker.is_running


def test_worker_stays_resident_when_idle_unload_is_disabled() -> None:
    worker = InferenceWorker(
        _make_settings(idle_unload_seconds=0),
        worker_target=_fake_worker_main,
    )
    try:
        backend_name, dimension = worker.startup_probe()
        assert backend_name == "fake_cpu"
        assert dimension == 512
        assert worker.is_running

        pixel = np.zeros((1, 3, 256, 256), dtype=np.float32)
        first_pid = worker.embed_images([pixel])[0, 0]
        time.sleep(0.3)
        assert worker.is_running
        assert worker.embed_images([pixel])[0, 0] == first_pid
    finally:
        worker.close()
        assert not worker.is_running


def test_worker_propagates_startup_failure() -> None:
    worker = InferenceWorker(
        _make_settings(idle_unload_seconds=300),
        worker_target=_failing_worker_main,
    )
    try:
        with pytest.raises(RuntimeError, match="simulated driver failure"):
            worker.startup_probe()
        assert not worker.is_running
    finally:
        worker.close()


def test_parent_import_stays_free_of_heavy_inference_packages() -> None:
    code = (
        "import sys, mobileclip_embed.worker, mobileclip_embed.settings; "
        "heavy = [m for m in ('torch', 'onnxruntime', 'openvino', 'numpy') if m in sys.modules]; "
        "assert not heavy, f'unexpected heavy imports: {heavy}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
