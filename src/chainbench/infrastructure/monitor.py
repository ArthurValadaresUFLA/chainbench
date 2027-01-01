"""Medição de tempo, CPU, memória e disco de um trecho de código."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from types import TracebackType
from typing import Any

import psutil

from chainbench.domain import Measurement

PROC_IO = Path("/proc/self/io")


def read_disk_bytes(path: Path = PROC_IO) -> int | None:
    """Bytes realmente lidos do armazenamento pelo processo (somente Linux)."""
    try:
        for line in path.read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def drop_page_cache(directory: Path) -> None:
    """Pede ao kernel que descarte o cache dos pesos, aproximando uma leitura fria."""
    if not hasattr(os, "posix_fadvise"):
        return
    for file in directory.rglob("*"):
        if file.is_file():
            descriptor = os.open(file, os.O_RDONLY)
            try:
                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(descriptor)


class ResourceMonitor:
    """Context manager que amostra o RSS em uma thread e produz um ``Measurement``."""

    def __init__(self, interval_s: float = 0.005, cuda: Any = None) -> None:
        self._interval = interval_s
        self._cuda = cuda
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._peak = 0
        self.result: Measurement | None = None

    def _sample(self) -> None:
        self._peak = max(self._peak, self._process.memory_info().rss)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self) -> ResourceMonitor:
        self._stop.clear()
        self._peak = 0
        self._sample()
        if self._cuda is not None:
            self._cuda.reset_peak_memory_stats()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._disk = read_disk_bytes()
        self._cpu = time.process_time()
        self._wall = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self._cuda is not None:
                self._cuda.synchronize()
            wall = time.perf_counter() - self._wall
            cpu = time.process_time() - self._cpu
            disk = read_disk_bytes()
        finally:
            self._stop.set()
            self._thread.join()
        self._sample()
        self.result = Measurement(
            wall_s=wall,
            cpu_s=cpu,
            peak_rss_mb=self._peak / 1e6,
            disk_read_mb=None if disk is None or self._disk is None else (disk - self._disk) / 1e6,
            gpu_peak_mb=None if self._cuda is None else self._cuda.max_memory_allocated() / 1e6,
        )
