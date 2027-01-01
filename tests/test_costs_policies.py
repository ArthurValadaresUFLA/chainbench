from __future__ import annotations

import pytest

from chainbench.analysis.costs import CostRegistry, weights_gb
from chainbench.analysis.policies import Footprint, policy_for
from chainbench.domain import Compute, ModelSpec, PipelineSpec, Policy, Task, Workload
from chainbench.domain.errors import ChainbenchError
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
    with pytest.raises(ChainbenchError):
        CostRegistry.estimate(spec, Workload(), 2)


def _stages() -> dict[Task, Footprint]:
    keys = {Task.STT: "whisper-base-en", Task.NLU: "qwen-1_5b", Task.TTS: "mms-tts-eng"}
    return {
        task: Footprint(MODELS[key], weights_gb(MODELS[key], 2), Compute(1, 1, 0.1))
        for task, key in keys.items()
    }


def _spec(policy: Policy, resident: int = 0) -> PipelineSpec:
    return PipelineSpec("p", "a", "b", "c", policy, resident)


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
