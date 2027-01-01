from __future__ import annotations

import subprocess
import threading
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure import audio, download, monitor, sysinfo
from chainbench.infrastructure.catalog import load_scenario
from chainbench.presentation.progress import NullProgress, RichProgress


def test_resource_monitor_measures_work() -> None:
    calls: list[str] = []
    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda: calls.append("reset"),
        synchronize=lambda: calls.append("sync"),
        max_memory_allocated=lambda: 3_000_000,
    )
    with monitor.ResourceMonitor(interval_s=0.001, cuda=cuda) as probe:
        sum(range(2_000_000))
    assert probe.result is not None
    assert probe.result.wall_s > 0 and probe.result.cpu_s > 0
    assert probe.result.peak_rss_mb is not None and probe.result.peak_rss_mb > 1
    assert probe.result.gpu_peak_mb == 3
    assert calls == ["reset", "sync"]


def test_resource_monitor_stops_thread_on_error() -> None:
    def fail_sync() -> None:
        raise RuntimeError("sync falhou")

    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda: None,
        synchronize=fail_sync,
        max_memory_allocated=lambda: 0,
    )
    before = threading.active_count()
    probe = monitor.ResourceMonitor(interval_s=0.001, cuda=cuda)
    with pytest.raises(RuntimeError, match="sync falhou"), probe:
        pass
    assert threading.active_count() == before


def test_resource_monitor_reports_disk_and_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([100, 350])
    monkeypatch.setattr(monitor, "read_disk_bytes", lambda path=None: next(values))
    with monitor.ResourceMonitor(interval_s=0.001) as probe:
        pass
    assert probe.result is not None
    assert probe.result.disk_read_mb == pytest.approx(0.00025)
    assert probe.result.gpu_peak_mb is None


def test_disk_counter(tmp_path: Path) -> None:
    source = tmp_path / "io"
    source.write_text("rchar: 1\nread_bytes: 42\n")
    assert monitor.read_disk_bytes(source) == 42
    source.write_text("rchar: 1\n")
    assert monitor.read_disk_bytes(source) is None
    assert monitor.read_disk_bytes(tmp_path / "missing") is None


def test_drop_page_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "w.bin").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    monitor.drop_page_cache(tmp_path)
    monkeypatch.delattr("os.posix_fadvise", raising=False)
    monitor.drop_page_cache(tmp_path)
    assert (tmp_path / "w.bin").read_bytes() == b"x"


def test_package_versions_skips_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def version(name: str) -> str:
        if name == "rich":
            raise metadata.PackageNotFoundError(name)
        return f"v-{name}"

    monkeypatch.setattr(metadata, "version", version)
    versions = sysinfo.package_versions()
    assert "rich" not in versions and versions["click"] == "v-click"


def test_sysinfo_without_gpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    info = sysinfo.collect()
    assert info["gpus"] == ["nenhuma GPU detectada por nvidia-smi"]
    assert sysinfo.board_model(tmp_path / "none") is None
    assert sysinfo.cpu_model(tmp_path / "none")
    cpuinfo = tmp_path / "cpu"
    cpuinfo.write_text("model name : Fake CPU\n")
    assert sysinfo.cpu_model(cpuinfo) == "Fake CPU"
    cpuinfo.write_text("other: 1\n")
    assert sysinfo.cpu_model(cpuinfo) != "Fake CPU"


def test_gpu_query(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        "subprocess.run", lambda *a, **k: SimpleNamespace(stdout="Tegra, 8 GiB\n\n")
    )
    assert sysinfo.gpus() == ["Tegra, 8 GiB"]

    def fail(*args: object, **kwargs: object) -> None:
        raise subprocess.SubprocessError

    monkeypatch.setattr("subprocess.run", fail)
    assert sysinfo.gpus() == []


def test_wav_roundtrip_and_format_check(tmp_path: Path) -> None:
    path = tmp_path / "a" / "x.wav"
    audio.write_wav(path, [0.0, 0.5, -2.0], 16000)
    np.testing.assert_allclose(audio.read_wav(path, 16000), [0, 0.5, -1], atol=1e-3)
    with pytest.raises(ChainbenchError, match="8000"):
        audio.read_wav(path, 8000)
    with pytest.raises(ChainbenchError):
        audio.read_wav(tmp_path / "missing.wav", 16000)


class FakeHub:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    def list_repo_files(self, repo: str) -> list[str]:
        if self.error:
            raise self.error
        return ["config.json", "model.safetensors", "pytorch_model.bin", "onnx/m.onnx"]

    def snapshot_download(self, repo: str, local_dir: str, allow_patterns: list[str]) -> None:
        self.calls += 1
        Path(local_dir).mkdir(parents=True)
        assert allow_patterns == ["config.json", "model.safetensors"]


def test_download_happens_once(tmp_path: Path) -> None:
    hub = FakeHub()
    downloader = download.ModelDownloader(tmp_path, hub)
    specs = download.required_models(load_scenario("en"))
    observer = NullProgress()
    downloader.download_all([specs[0], specs[0]], observer)
    assert hub.calls == 1 and len(observer.labels) == 2
    assert len({s.key for s in specs}) == len(specs)


def test_select_files() -> None:
    assert download.select_files(["pytorch_model.bin", "a.txt"]) == ["a.txt", "pytorch_model.bin"]
    with pytest.raises(ChainbenchError):
        download.select_files(["config.json"])


@pytest.mark.parametrize("error", [OSError("rede"), ChainbenchError("rede")])
def test_download_errors(tmp_path: Path, error: Exception) -> None:
    spec = load_scenario("en").models["mms-tts-eng"]
    with pytest.raises(ChainbenchError, match="rede"):
        download.ModelDownloader(tmp_path, FakeHub(error)).download(spec)


def test_missing_optional_dependency() -> None:
    with pytest.raises(ChainbenchError, match="--extra hf"):
        download.import_optional("surely_not_installed_pkg")


def test_rich_progress_advances() -> None:
    with RichProgress(2) as progress:
        progress.advance("a")
        progress.advance("b")
