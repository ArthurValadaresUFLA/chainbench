from __future__ import annotations

import pytest

from chainbench.analysis.costs import CostRegistry, weights_gb
from chainbench.analysis.policies import Footprint, policy_for
from chainbench.domain import Compute, ModelSpec, PipelineSpec, Policy, Task, Workload
from chainbench.domain.errors import ChainbenchError
from chainbench.domain.families import FAMILIES, family_meta
from chainbench.infrastructure.catalog import load_models

MODELS = load_models()


def test_weights_size() -> None:
    assert weights_gb(MODELS["qwen-1_5b"], 2) == pytest.approx(3.088)


@pytest.mark.parametrize("key", ["whisper-small-en", "nli-roberta", "smollm2-135m", "mms-tts-eng"])
def test_cost_grows_with_workload(key: str) -> None:
    small = CostRegistry.estimate(MODELS[key], Workload(1, 10, 5, 2), 2)
    large = CostRegistry.estimate(MODELS[key], Workload(4, 40, 20, 8), 2)
    assert 0 < small.gflops < large.gflops
    assert 0 < small.mem_traffic_gb < large.mem_traffic_gb


def test_whisper_encoder_matches_published_order_of_magnitude() -> None:
    cost = CostRegistry.estimate(MODELS["whisper-small-en"], Workload(output_tokens=1), 2)
    assert 250 < cost.gflops < 450


def test_distilled_decoder_is_cheaper() -> None:
    load = Workload(audio_seconds=3, output_tokens=40)
    distilled = CostRegistry.estimate(MODELS["distil-small-en"], load, 2)
    original = CostRegistry.estimate(MODELS["whisper-small-en"], load, 2)
    assert distilled.gflops < original.gflops
    assert distilled.weight_passes == 40


def test_unknown_family() -> None:
    spec = ModelSpec("x", "x/x", Task.NLU, "rnn", 1, 1, 1)
    with pytest.raises(ChainbenchError, match="família desconhecida"):
        CostRegistry.estimate(spec, Workload(), 2)
    with pytest.raises(ChainbenchError, match="família desconhecida"):
        family_meta("rnn")


def test_family_registry_covers_catalog() -> None:
    assert {spec.family for spec in MODELS.values()} <= set(FAMILIES)
    assert family_meta("decoder_lm").supports_layer_streaming
    assert not family_meta("nli").supports_layer_streaming


@pytest.mark.parametrize(
    ("family", "load", "expected"),
    [
        (
            "nli",
            Workload(input_tokens=5, candidates=2),
            Compute(0.20000096, 0.02000128, 0.00000032),
        ),
        (
            "decoder_lm",
            Workload(input_tokens=3, output_tokens=2, candidates=1),
            Compute(0.1000008, 0.02000072, 0.00000024),
        ),
    ],
)
def test_cost_exact_values_for_small_models(family: str, load: Workload, expected: Compute) -> None:
    spec = ModelSpec("m", "x/x", Task.NLU, family, 10.0, 2, 4, vocab=8)
    result = CostRegistry.estimate(spec, load, 2)
    assert result.gflops == pytest.approx(expected.gflops, abs=1e-12)
    assert result.mem_traffic_gb == pytest.approx(expected.mem_traffic_gb, abs=1e-12)
    assert result.activation_gb == pytest.approx(expected.activation_gb, abs=1e-12)


def test_vits_cost_exact_value() -> None:
    cost = CostRegistry.estimate(MODELS["mms-tts-eng"], Workload(audio_seconds=1), 2)
    assert cost.gflops == pytest.approx(30.0, abs=1e-12)
    assert cost.mem_traffic_gb == pytest.approx(0.088984, abs=1e-12)
    assert cost.activation_gb == pytest.approx(0.002048, abs=1e-12)


def test_whisper_cost_exact_value() -> None:
    spec = ModelSpec(
        "w", "x/x", Task.STT, "whisper", 10.0, 2, 4, vocab=8, encoder_params_m=4.0, encoder_layers=1
    )
    cost = CostRegistry.estimate(spec, Workload(output_tokens=3), 2)
    assert cost.gflops == pytest.approx(12.072144096, abs=1e-9)
    assert cost.mem_traffic_gb == pytest.approx(0.044240288, abs=1e-12)
    assert cost.activation_gb == pytest.approx(0.000096096, abs=1e-12)
    assert cost.weight_passes == 3


def _stages() -> dict[Task, Footprint]:
    keys = {Task.STT: "whisper-base-en", Task.NLU: "qwen-1_5b", Task.TTS: "mms-tts-eng"}
    return {
        task: Footprint(MODELS[key], weights_gb(MODELS[key], 2), Compute(1, 1, 0.1))
        for task, key in keys.items()
    }


def _spec(policy: Policy, resident: int = 0) -> PipelineSpec:
    return PipelineSpec("p", "a", "b", "c", policy, resident)


def test_policies_exact_values() -> None:
    weights = {Task.STT: 0.1, Task.NLU: 0.2, Task.TTS: 0.05}
    activations = {Task.STT: 0.02, Task.NLU: 0.05, Task.TTS: 0.01}
    spec = ModelSpec("x", "x/x", Task.NLU, "decoder_lm", 100.0, 4, 10, vocab=100)
    stages = {
        task: Footprint(spec, weights[task], Compute(1, 1, activations[task], 3)) for task in Task
    }
    resident = policy_for(_spec(Policy.RESIDENT))
    sequential = policy_for(_spec(Policy.SEQUENTIAL))
    stream = policy_for(_spec(Policy.LAYER_STREAMING, 2))
    assert resident.peak_memory_gb(stages) == pytest.approx(0.4, abs=1e-12)
    assert sequential.peak_memory_gb(stages) == pytest.approx(0.25, abs=1e-12)
    assert sequential.disk_gb(Task.NLU, stages) == pytest.approx(0.2, abs=1e-12)
    assert stream.peak_memory_gb(stages) == pytest.approx(0.3500005, abs=1e-12)
    assert stream.disk_gb(Task.NLU, stages) == pytest.approx(0.299997, abs=1e-12)


def test_policies_trade_memory_for_disk() -> None:
    stages = _stages()
    resident = policy_for(_spec(Policy.RESIDENT))
    sequential = policy_for(_spec(Policy.SEQUENTIAL))
    stream0 = policy_for(_spec(Policy.LAYER_STREAMING))
    stream14 = policy_for(_spec(Policy.LAYER_STREAMING, 14))
    assert sequential.peak_memory_gb(stages) < resident.peak_memory_gb(stages)
    assert (
        stream0.peak_memory_gb(stages)
        < stream14.peak_memory_gb(stages)
        < resident.peak_memory_gb(stages)
    )
    assert resident.disk_gb(Task.NLU, stages) == 0
    assert sequential.disk_gb(Task.NLU, stages) == stages[Task.NLU].weights_gb
    assert stream0.disk_gb(Task.STT, stages) == 0
    assert stream0.disk_gb(Task.NLU, stages) == pytest.approx(
        2 * stream14.disk_gb(Task.NLU, stages)
    )
