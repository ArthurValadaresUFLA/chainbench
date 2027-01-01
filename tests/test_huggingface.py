"""Fluxo do backend real com dublês: não valida a integração com as bibliotecas."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chainbench.application.runner import run_pipeline
from chainbench.backends import BackendConfig, registry
from chainbench.backends.audio_cache import AudioCache
from chainbench.backends.device import resolve_device
from chainbench.backends.huggingface import HuggingFaceBackend
from chainbench.backends.runtimes import Context, Runtime, VitsRuntime
from chainbench.domain import Intent, PipelineSpec, Policy, Scenario, Task
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure.catalog import load_scenario
from chainbench.presentation.progress import NullProgress
from tests import fakes


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    for key in load_scenario("en").models:
        (tmp_path / key).mkdir()
        (tmp_path / key / ".complete").touch()
    return tmp_path


def install(monkeypatch: pytest.MonkeyPatch, cuda: bool = False, **options: Any) -> fakes.Fakes:
    table = fakes.modules(cuda, **options)
    for module in ("huggingface", "strategies"):
        name = f"chainbench.backends.{module}.import_optional"
        monkeypatch.setattr(name, table.__getitem__)
    return table


def pipeline(scenario: Scenario, name: str) -> PipelineSpec:
    return next(p for p in load_scenario("en").pipelines if p.name == name)


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize(
    "name", ["chain-distilled", "chain-llm-135m", "chain-llm-135m-seq", "large-stream-14"]
)
def test_every_policy_runs(
    scenario: Scenario,
    models_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    cuda: bool,
) -> None:
    install(monkeypatch, cuda)
    config = BackendConfig("hf", models_dir)
    records = run_pipeline(config, scenario, pipeline(scenario, name), NullProgress())
    assert len(records) == 3 * 3 * 2
    nlu = [r for r in records if r.task is Task.NLU]
    assert nlu[0].output == scenario.intents[1].name
    # A contagem de FLOPs sobrevive ao aquecimento.
    assert records[0].measurement is not None
    assert records[0].measurement.gflops == 2
    assert records[3].measurement is not None and records[3].measurement.gflops is None
    assert (records[0].measurement.gpu_peak_mb is not None) is cuda


def test_fakes_do_not_share_state() -> None:
    first, second = fakes.modules(), fakes.modules()
    first.loads.append(("x", {}))
    first.labels.clear()
    first.generate_error = RuntimeError("x")
    assert second.loads == []
    assert second.labels
    assert second.generate_error is None


def test_resolve_device_directly() -> None:
    assert resolve_device(SimpleNamespace(cuda=None), "auto") == "cpu"
    assert resolve_device(SimpleNamespace(cuda=None), "cpu") == "cpu"
    available = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert resolve_device(available, "auto") == "cuda"
    no_archs = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (8, 6),
            get_arch_list=lambda: [],
        )
    )
    assert resolve_device(no_archs, "auto") == "cuda"
    broken = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (_ for _ in ()).throw(RuntimeError("erro")),
            get_arch_list=lambda: ["sm_86"],
        )
    )
    assert resolve_device(broken, "auto") == "cuda"
    missing = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert resolve_device(missing, "auto") == "cuda"
    supported = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (8, 6),
            get_arch_list=lambda: ["sm_86"],
        )
    )
    assert resolve_device(supported, "auto") == "cuda"
    unsupported = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda: (6, 1),
            get_arch_list=lambda: ["sm_86"],
        )
    )
    with pytest.warns(RuntimeWarning, match="sm_61"):
        assert resolve_device(unsupported, "auto") == "cpu"


def test_audio_cache_synthesizes_reuses_and_invalidates(scenario: Scenario, tmp_path: Path) -> None:
    table = fakes.modules()
    context = Context(
        torch=table["torch"],
        transformers=table["transformers"],
        device="cpu",
        language="en",
        offload_dir=tmp_path / "offload",
    )
    created = 0

    def runtime_for(target: Scenario, key: str) -> Runtime:
        nonlocal created
        created += 1
        return VitsRuntime(target.models[key], tmp_path / key, context)

    cache = AudioCache(tmp_path, runtime_for, table["torch"])
    one = replace(scenario, samples=scenario.samples[:1])
    first = cache.load(one)
    assert created == 1
    assert set(first) == {one.samples[0].id}
    wav = next(tmp_path.glob("audio/*/*.wav"))
    assert wav.with_suffix(".txt").read_text() == one.samples[0].text
    cache.load(one)
    assert created == 1
    changed = replace(one, samples=(replace(one.samples[0], text="outro comando"),))
    cache.load(changed)
    assert created == 2
    own = replace(one.samples[0], audio_path=str(wav))
    cache.load(replace(one, samples=(own,)))
    assert created == 2


def test_unsupported_gpu_falls_back_to_cpu(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = install(monkeypatch, cuda=True, capability=(6, 1))
    backend = HuggingFaceBackend(models_dir, count_flops=False)
    with pytest.warns(RuntimeWarning, match="sm_61"):
        backend.prepare(pipeline(scenario, "chain-llm-135m-seq"), scenario)
    assert backend.context.device == "cpu"
    vits = next(o for kind, o in env.loads if kind == "VitsModel")
    assert vits["torch_dtype"] == "fp32"
    backend.close()


def test_supported_gpu_uses_cuda(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch, cuda=True, capability=(7, 5))
    backend = HuggingFaceBackend(models_dir, count_flops=False)
    backend.prepare(pipeline(scenario, "chain-llm-135m-seq"), scenario)
    assert backend.context.device == "cuda"
    backend.close()


def test_explicit_cuda_without_kernels_fails_clearly(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch, cuda=True, capability=(6, 1))
    backend = HuggingFaceBackend(models_dir, "cuda")
    with pytest.raises(ChainbenchError, match="--device cpu"):
        backend.prepare(pipeline(scenario, "chain-llm-135m-seq"), scenario)


def test_streaming_device_map(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = install(monkeypatch)
    backend = HuggingFaceBackend(models_dir, count_flops=False)
    backend.prepare(pipeline(scenario, "large-stream-14"), scenario)
    options: dict[str, Any] = next(o for kind, o in env.loads if kind == "AutoModelForCausalLM")
    layers = [v for k, v in options["device_map"].items() if k.startswith("model.layers.")]
    assert layers.count("cpu") == 14 and layers.count("disk") == 14
    backend.close()


def test_audio_cache_and_user_audio(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = install(monkeypatch)
    spec = pipeline(scenario, "chain-llm-135m-seq")
    HuggingFaceBackend(models_dir).prepare(spec, scenario)
    assert any(kind == "VitsModel" for kind, _ in env.loads)
    env.loads.clear()
    HuggingFaceBackend(models_dir).prepare(spec, scenario)
    assert not env.loads  # cache reaproveitado; política sequencial adia a carga
    wav = next(models_dir.glob("audio/*/*.wav"))
    own = replace(scenario, samples=(replace(scenario.samples[0], audio_path=str(wav)),))
    HuggingFaceBackend(models_dir).prepare(spec, own)


def test_errors(scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = install(monkeypatch)
    backend = HuggingFaceBackend(models_dir, "cpu")
    with pytest.raises(ChainbenchError, match="prepare"):
        _ = backend.context
    backend.close()
    with pytest.raises(ChainbenchError, match="prepare"):
        backend.run_sample(scenario.samples[0])
    bad = PipelineSpec("p", "whisper-base-en", "nli-roberta", "mms-tts-eng", Policy.LAYER_STREAMING)
    with pytest.raises(ChainbenchError, match="decoder"):
        backend.prepare(bad, scenario)
    env.labels.clear()
    env.labels["x"] = 0
    backend.prepare(pipeline(scenario, "chain-distilled"), scenario)
    with pytest.raises(ChainbenchError, match="entailment"):
        backend.run_sample(scenario.samples[0])
    expanded = replace(
        scenario,
        intents=scenario.intents + tuple(Intent(f"i{n}", "d", "r") for n in range(10)),
    )
    backend.prepare(pipeline(scenario, "chain-llm-135m"), expanded)
    with pytest.raises(ChainbenchError, match="9 intenções"):
        backend.run_sample(scenario.samples[0])


def test_sequential_unloads_on_inference_error(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = install(monkeypatch)
    env.generate_error = RuntimeError("falha na inferência")
    unloaded: list[str] = []
    original_unload = Runtime.unload

    def unload(runtime: Runtime) -> None:
        unloaded.append(runtime.spec.key)
        original_unload(runtime)

    monkeypatch.setattr(Runtime, "unload", unload)
    spec = pipeline(scenario, "chain-llm-135m-seq")
    backend = HuggingFaceBackend(models_dir, count_flops=False)
    backend.prepare(spec, scenario)
    with pytest.raises(RuntimeError, match="falha na inferência"):
        backend.run_sample(scenario.samples[0])
    assert unloaded == [spec.stt]
    backend.close()


def test_multilingual_whisper(models_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
    scenario = load_scenario("pt")
    backend = HuggingFaceBackend(models_dir)
    backend.prepare(scenario.pipelines[0], replace(scenario, samples=scenario.samples[:1]))
    assert backend.run_sample(scenario.samples[0])[0].text == "stop now"


def test_runtime_for_missing_implementation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(registry.RUNTIMES, "vits")
    with pytest.raises(ChainbenchError, match="runtime"):
        registry.runtime_for("vits")


def test_missing_measurement_is_reported(
    scenario: Scenario, models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch)

    class NoResultMonitor:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.result = None

        def __enter__(self) -> NoResultMonitor:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("chainbench.backends.huggingface.ResourceMonitor", NoResultMonitor)
    backend = HuggingFaceBackend(models_dir, count_flops=False)
    backend.prepare(pipeline(scenario, "chain-distilled"), scenario)
    with pytest.raises(ChainbenchError, match="medição"):
        backend.run_sample(scenario.samples[0])
    backend.close()
