"""支持空闲自动卸载的独立推理子进程管理。"""

from __future__ import annotations

import logging
import multiprocessing
import os
from collections.abc import Callable
from multiprocessing.connection import Connection
from threading import Lock, Timer
from typing import TYPE_CHECKING, Any

from .settings import Settings

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger("uvicorn.error")

_WORKER_STOP_TIMEOUT_SECONDS = 5.0
_WORKER_KILL_TIMEOUT_SECONDS = 2.0


def _configure_cpu_thread_env(settings: Settings) -> None:
    """在导入底层数学库前限定线程数，确保纯 CPU 推理遵守单核默认配置。"""
    threads = str(settings.cpu_inference_threads)
    for env_name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_name] = threads


def _worker_main(settings: Settings, conn: Connection) -> None:
    """独立 spawn 推理子进程入口。"""
    _configure_cpu_thread_env(settings)
    # 延迟导入避免父进程常驻 onnxruntime/openvino 内存。
    from .runtime import load_backend, probe_backend_dimension

    try:
        backend_name, backend = load_backend(settings)
        dimension = probe_backend_dimension(backend)
        conn.send(("ready", {"backend_name": backend_name, "dimension": dimension}))
    except Exception as error:
        try:
            conn.send(("error", type(error).__name__, str(error)))
        except OSError:
            pass
        return

    try:
        while True:
            try:
                command, payload = conn.recv()
            except EOFError:
                break

            if command == "shutdown":
                break

            try:
                if command == "embed_images":
                    result = backend.embed_images(payload)
                else:
                    raise RuntimeError(f"未知的推理子进程指令: {command}")
                conn.send(("ok", result))
            except Exception as error:
                conn.send(("error", type(error).__name__, str(error)))
    finally:
        conn.close()


class InferenceWorker:
    """按需拉起并在空闲超时后自动退出的推理子进程控制器。"""

    def __init__(
        self,
        settings: Settings,
        *,
        worker_target: Callable[[Settings, Connection], None] = _worker_main,
    ) -> None:
        self._settings = settings
        self._worker_target = worker_target
        self._ctx = multiprocessing.get_context("spawn")
        self._lock = Lock()
        self._process: Any = None
        self._conn: Connection | None = None
        self._idle_timer: Timer | None = None
        self._generation = 0
        self._closed = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.is_alive()

    def startup_probe(self) -> tuple[str, int]:
        """启动时校验后端并探测维度；若开启空闲卸载，探测完成后立即释放内存。"""
        with self._lock:
            if self._closed:
                raise RuntimeError("推理子进程控制器已关闭")
            info = self._start_locked()
            backend_name = str(info["backend_name"])
            dimension = int(info["dimension"])
            if self._settings.idle_unload_seconds > 0:
                self._stop_locked(reason="startup probe completed")
            return backend_name, dimension

    def embed_images(self, pixels: list[np.ndarray]) -> np.ndarray:
        return self._call("embed_images", pixels)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_timer_locked()
            self._stop_locked(reason="service shutdown")

    def _call(self, command: str, payload: Any) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise RuntimeError("推理子进程控制器已关闭")
            self._cancel_timer_locked()
            self._generation += 1
            generation = self._generation

            if self._process is None or not self._process.is_alive():
                self._stop_locked(reason="cleaning up dead worker")
                self._start_locked()

            assert self._conn is not None
            try:
                self._conn.send((command, payload))
                response = self._conn.recv()
            except (EOFError, OSError) as error:
                self._stop_locked(reason="worker communication failure")
                raise RuntimeError(f"推理子进程在执行 {command} 时通信失败") from error

            if self._settings.idle_unload_seconds > 0 and not self._closed:
                self._schedule_idle_unload_locked(generation)

            status = response[0]
            if status == "ok":
                return response[1]
            if status == "error":
                _, error_name, error_message = response
                raise RuntimeError(f"推理子进程异常 {error_name}: {error_message}")
            raise RuntimeError(f"推理子进程返回未知响应: {status!r}")

    def _start_locked(self) -> dict[str, Any]:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        process = self._ctx.Process(
            target=self._worker_target,
            args=(self._settings, child_conn),
            daemon=True,
        )
        process.start()
        child_conn.close()

        try:
            response = parent_conn.recv()
        except (EOFError, OSError) as error:
            parent_conn.close()
            self._terminate_process(process)
            raise RuntimeError("推理子进程在就绪前意外退出") from error

        if response[0] == "ready":
            self._process = process
            self._conn = parent_conn
            logger.info(
                "推理子进程已启动 (pid=%s, backend=%s)",
                process.pid,
                response[1]["backend_name"],
            )
            return response[1]

        parent_conn.close()
        self._terminate_process(process)
        if response[0] == "error":
            _, _, error_message = response
            raise RuntimeError(error_message)
        raise RuntimeError(f"推理子进程启动响应异常: {response!r}")

    def _schedule_idle_unload_locked(self, generation: int) -> None:
        timer = Timer(
            self._settings.idle_unload_seconds,
            self._unload_if_idle,
            args=(generation,),
        )
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _cancel_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _unload_if_idle(self, expected_generation: int) -> None:
        with self._lock:
            if self._closed or self._generation != expected_generation:
                return
            self._idle_timer = None
            if self._process is None:
                return
            self._stop_locked(
                reason=f"idle for {self._settings.idle_unload_seconds}s"
            )

    def _stop_locked(self, *, reason: str) -> None:
        conn = self._conn
        process = self._process
        self._conn = None
        self._process = None

        if conn is not None:
            try:
                conn.send(("shutdown", None))
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

        if process is not None:
            pid = process.pid
            self._terminate_process(process)
            logger.info("推理子进程已释放 (pid=%s, reason=%s)", pid, reason)

    @staticmethod
    def _terminate_process(process: Any) -> None:
        if process.is_alive():
            process.join(timeout=_WORKER_STOP_TIMEOUT_SECONDS)
        if process.is_alive():
            process.terminate()
            process.join(timeout=_WORKER_KILL_TIMEOUT_SECONDS)
        if process.is_alive():
            process.kill()
            process.join(timeout=_WORKER_KILL_TIMEOUT_SECONDS)
        try:
            process.close()
        except ValueError:
            pass
