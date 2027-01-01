from __future__ import annotations

import pickle
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from chainbench.domain import PipelineSpec, Policy, Sample, Scenario, Task
from chainbench.domain.errors import ChainbenchError
from chainbench.infrastructure import catalog


@pytest.mark.parametrize("name", ["en", "pt"])
def test_builtin_scenarios_are_valid(name: str) -> None:
    scenario = catalog.load_scenario(name)
    assert len(scenario.samples) == 24
    assert scenario.dtype_bytes == 2
    assert {p.group for p in scenario.pipelines} == {"chain", "large"}


def test_model_key_follows_task(scenario: Scenario) -> None:
    pipeline = scenario.pipelines[0]
    assert [pipeline.model_key(t) for t in Task] == [pipeline.stt, pipeline.nlu, pipeline.tts]


def test_toml_path_is_used_as_is() -> None:
    assert catalog.scenario_path("a/b.toml") == Path("a/b.toml")


def test_unreadable_and_malformed_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("= nope")
    for path in (bad, tmp_path / "missing.toml"):
        with pytest.raises(ChainbenchError):
            catalog.read_toml(path)
    bad.write_text('[m]\ntask = "xyz"')
    with pytest.raises(ChainbenchError, match="modelo inválido"):
        catalog.load_models(bad)
    bad.write_text('name = "x"')
    with pytest.raises(ChainbenchError, match="cenário inválido"):
        catalog.load_scenario(str(bad))


def test_dataset_audio_paths_are_relative_to_csv(tmp_path: Path) -> None:
    data = tmp_path / "d.csv"
    data.write_text("id,text,intent,audio_path\n1,oi,chat,a.wav\n2,oi,chat,\n")
    first, second = catalog.load_samples(data)
    assert first.audio_path == str(tmp_path / "a.wav")
    assert second.audio_path is None
    data.write_text("id,text\n1,oi\n")
    with pytest.raises(ChainbenchError, match="dataset inválido"):
        catalog.load_samples(data)


def _pipeline(**changes: Any) -> PipelineSpec:
    base = PipelineSpec("p", "whisper-base-en", "qwen-0_5b", "mms-tts-eng")
    return replace(base, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"dtype": "int3"},
        {"language": "fr"},
        {"repetitions": 0},
        {"latency_budget_s": 0.0},
        {"samples": ()},
        {"reference_tts": "nope"},
        {"reference_tts": "whisper-base-en"},
        {"samples": (Sample("1", "x", "unknown"),)},
        {"pipelines": (_pipeline(), _pipeline())},
        {"pipelines": (_pipeline(stt="nope"),)},
        {"pipelines": (_pipeline(stt="mms-tts-eng"),)},
        {"pipelines": (_pipeline(nlu="nli-roberta", policy=Policy.LAYER_STREAMING),)},
        {"pipelines": (_pipeline(policy=Policy.LAYER_STREAMING, resident_layers=24),)},
    ],
)
def test_validation_rejects(scenario: Scenario, changes: dict[str, Any]) -> None:
    with pytest.raises(ChainbenchError):
        replace(scenario, **changes)


def test_domain_rejects_unknown_or_mismatched_family(scenario: Scenario) -> None:
    pipeline = scenario.pipelines[0]
    stt = replace(scenario.models[pipeline.stt], family="nli")
    with pytest.raises(ChainbenchError, match="família"):
        replace(scenario, models={**scenario.models, pipeline.stt: stt})
    unknown = replace(scenario.models[pipeline.stt], family="rnn")
    with pytest.raises(ChainbenchError, match="desconhecida"):
        replace(scenario, models={**scenario.models, pipeline.stt: unknown})


def test_domain_rejects_duplicate_ids_and_intents(scenario: Scenario) -> None:
    with pytest.raises(ChainbenchError, match="amostra"):
        replace(scenario, samples=(scenario.samples[0], scenario.samples[0]))
    first = scenario.intents[0]
    with pytest.raises(ChainbenchError, match="intenção"):
        replace(scenario, intents=(first, first))


def test_domain_models_are_immutable(scenario: Scenario) -> None:
    with pytest.raises(TypeError):
        cast(Any, scenario.models)["x"] = scenario.models["whisper-base-en"]


def test_scenario_pickle_preserves_immutable_models(scenario: Scenario) -> None:
    restored = pickle.loads(pickle.dumps(scenario))
    assert dict(restored.models) == dict(scenario.models)
    with pytest.raises(TypeError):
        cast(Any, restored.models)["x"] = scenario.models["whisper-base-en"]
