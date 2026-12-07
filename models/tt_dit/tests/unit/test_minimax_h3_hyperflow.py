# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests for HyperFlow on the Turbo pipeline: the sampling contract read from the adapter
header, the schedule and endpoints the denoise loop is handed, and the float32 fusion of both time
embedders. Every failure here is silent on device -- a wrong grid, endpoint or embedder delta still
produces video."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from models.tt_dit.experimental.lora.h3_adapter_loader import h3_host_deltas
from models.tt_dit.pipelines.minimax_h3.hyperflow_minimax_h3 import MARKER_KEY, MiniMaxH3HyperFlow, validate_sigmas
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import AUDIO_SHIFT, VIDEO_SHIFT, MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import (
    HYPERFLOW_HOST_PREFIXES,
    MiniMaxH3TurboPipeline,
    bundle_base_timesteps,
)
from models.tt_dit.pipelines.minimax_h3.scheduler import shift_sigmas

# The header of minimax_h3_hyperflow_8step_v1.0.safetensors as published.
GRID_8STEP = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
PUBLISHED = {
    MARKER_KEY: "true",
    "hyperflow_version": "1.0",
    "hyperflow_gate": "0.25",
    "hyperflow_sigmas": json.dumps(list(GRID_8STEP)),
    "hyperflow_video_shift": "12.0",
    "hyperflow_audio_shift": "3.0",
    "tasks": json.dumps(["t2va", "fl2va", "ref2va"]),
    "compatible_subfolders": json.dumps(["transformer", "transformer_ref"]),
    "lora_alpha": "256",
    "lora_rank": "256",
}


def _metadata(**overrides) -> dict[str, str]:
    metadata = dict(PUBLISHED)
    for key, value in overrides.items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    return metadata


def _contract(**overrides) -> MiniMaxH3HyperFlow:
    contract = MiniMaxH3HyperFlow.from_adapter_metadata(
        _metadata(**overrides), video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT
    )
    assert contract is not None
    return contract


# ---------------------------------------------------------------- the contract


def test_the_published_header_parses():
    contract = _contract()
    assert (contract.num_grid_points, contract.num_forwards) == (9, 8)
    assert contract.gate == 0.25
    assert contract.sigmas == GRID_8STEP


def test_a_turbo_adapter_publishes_no_contract():
    assert MiniMaxH3HyperFlow.from_adapter_metadata({"alpha": "8"}, video_shift=6.0, audio_shift=3.0) is None
    assert MiniMaxH3HyperFlow.from_adapter_metadata(None, video_shift=12.0, audio_shift=3.0) is None


@pytest.mark.parametrize("dropped", ["hyperflow_version", "hyperflow_gate", "hyperflow_sigmas"])
def test_a_half_written_contract_raises(dropped, expect_error):
    with expect_error(ValueError, "missing"):
        _contract(**{dropped: None})


def test_a_pipeline_at_other_shifts_is_refused(expect_error):
    # The 768p Turbo shift: a deployment left at MINIMAX_H3_VIDEO_SHIFT=6 must not serve this file.
    with expect_error(ValueError, "cannot be reproduced"):
        MiniMaxH3HyperFlow.from_adapter_metadata(_metadata(), video_shift=6.0, audio_shift=AUDIO_SHIFT)


def test_only_the_adapters_own_step_count_or_a_listed_sub_grid_is_honoured(expect_error):
    contract = _contract()
    assert contract.at_steps(None) is contract
    assert contract.at_steps(9) is contract
    for steps in (50, 8, 6, 5):
        with expect_error(ValueError, "cannot be honoured"):
            contract.at_steps(steps)


def test_seven_steps_sample_six_forwards_on_the_adapters_own_nodes():
    """The last four forwards are the adapter's own; the first four are merged in pairs."""
    contract = _contract()
    short = contract.at_steps(7)
    assert short.sigmas == (1.0, 0.839236, 0.5, 0.296538, 0.160764, 0.068494, 0.0)
    assert set(short.sigmas) <= set(contract.sigmas)
    assert short.sigmas[-5:] == contract.sigmas[-5:]
    assert (short.num_grid_points, short.num_forwards) == (7, 6)
    assert (short.version, short.gate, short.video_shift, short.audio_shift, short.tasks, short.subfolders) == (
        contract.version,
        contract.gate,
        contract.video_shift,
        contract.audio_shift,
        contract.tasks,
        contract.subfolders,
    )
    assert contract.num_grid_points == 9


def test_task_and_partition_gates(expect_error):
    contract = _contract()
    for task in ("t2va", "fl2va", "ref2va"):
        contract.assert_supports_task(task)
    contract.assert_supports_subfolder("transformer_ref")
    with expect_error(ValueError, "transformer_ref"):
        _contract(compatible_subfolders=json.dumps(["transformer"])).assert_supports_subfolder("transformer_ref")


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
def test_the_grid_is_shifted_with_the_schedulers_own_formula(shift):
    sigmas = _contract().modality_sigmas(shift)
    assert torch.equal(sigmas, shift_sigmas(validate_sigmas(GRID_8STEP), shift))
    validate_sigmas(sigmas)


# ----------------------------------------------------- the pipeline's schedule hooks


PLAIN_ADAPTER = Path("/nonexistent/turbo.safetensors")


def _pipeline(
    *, warming: bool, contract: MiniMaxH3HyperFlow | None, lora_path: Path = PLAIN_ADAPTER
) -> MiniMaxH3TurboPipeline:
    """The schedule hooks read five attributes; skip the mesh-bound constructor, as ltx-server's hot-swap
    does when it turns a base pipeline into this class."""
    pipeline = object.__new__(MiniMaxH3TurboPipeline)
    pipeline.hyperflow = contract
    pipeline.lora_path = lora_path
    pipeline._warming = warming
    pipeline.video_shift = VIDEO_SHIFT
    pipeline.audio_shift = AUDIO_SHIFT
    return pipeline


def test_a_request_runs_the_adapters_grid_on_both_modalities():
    contract = _contract()
    video, audio = _pipeline(warming=False, contract=contract)._build_schedulers(9)
    assert torch.equal(video.sigmas, contract.modality_sigmas(VIDEO_SHIFT))
    assert torch.equal(audio.sigmas, contract.modality_sigmas(AUDIO_SHIFT))
    assert video.num_inference_steps == audio.num_inference_steps == 8


def test_a_seven_step_request_runs_the_sub_grid_on_both_modalities():
    contract = _contract()
    pipeline = _pipeline(warming=False, contract=contract)
    video, audio = pipeline._build_schedulers(7)
    short = contract.at_steps(7)
    assert torch.equal(video.sigmas, short.modality_sigmas(VIDEO_SHIFT))
    assert torch.equal(audio.sigmas, short.modality_sigmas(AUDIO_SHIFT))
    assert video.num_inference_steps == audio.num_inference_steps == 6
    # Each endpoint is the sub-grid's next node, and the adapter's own grid is back for the next request.
    endpoints = pipeline._step_endpoints(video, audio)
    for scheduler, endpoint in zip((video, audio), endpoints):
        assert torch.equal(endpoint[:-1], scheduler.timesteps[1:])
        assert float(endpoint[-1]) == 1.0
    assert pipeline.hyperflow is contract
    assert torch.equal(pipeline._build_schedulers(9)[0].sigmas, contract.modality_sigmas(VIDEO_SHIFT))


def test_a_request_at_another_step_count_is_refused(expect_error):
    with expect_error(ValueError, "cannot be honoured"):
        _pipeline(warming=False, contract=_contract())._build_schedulers(50)


def test_warmup_keeps_its_short_schedule():
    video, _ = _pipeline(warming=True, contract=_contract())._build_schedulers(3)
    assert video.num_inference_steps == 2


@pytest.mark.parametrize("warming", [False, True])
def test_the_endpoint_of_a_step_is_the_next_steps_timestep(warming):
    """`r_i = 1 - sigma_{i+1}`, so the last step aims at a clean sample. Warmup gets endpoints too,
    so it compiles the same forward a request runs."""
    pipeline = _pipeline(warming=warming, contract=_contract())
    video, audio = pipeline._build_schedulers(3 if warming else 9)
    endpoints = pipeline._step_endpoints(video, audio)
    assert endpoints is not None
    for scheduler, endpoint in zip((video, audio), endpoints):
        assert endpoint.numel() == scheduler.num_inference_steps
        assert torch.equal(endpoint[:-1], scheduler.timesteps[1:])
        assert float(endpoint[-1]) == 1.0


@pytest.mark.parametrize(
    ("contract", "bundle", "passed", "forwarded"),
    [
        (_contract(), False, None, len(GRID_8STEP)),
        (_contract(), False, len(GRID_8STEP), len(GRID_8STEP)),
        (_contract(), False, 50, 50),
        (None, False, None, "default"),
        (None, False, 5, 5),
        (None, True, None, 5),
    ],
    ids=[
        "hyperflow-omitted",
        "hyperflow-own-grid",
        "hyperflow-other",
        "turbo-omitted",
        "turbo-explicit",
        "bundle-omitted",
    ],
)
def test_an_omitted_step_count_defers_to_the_adapter(monkeypatch, tmp_path, contract, bundle, passed, forwarded):
    """A HyperFlow or FastH3 bundle request may leave the step count out; a mismatch still reaches
    `_build_schedulers`, which refuses it."""
    seen = {}
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: seen.update(kwargs))
    pipeline = _pipeline(
        warming=False, contract=contract, lora_path=_bundle_adapter(tmp_path) if bundle else PLAIN_ADAPTER
    )
    pipeline("a prompt", num_inference_steps=passed, seed=3)
    assert seen.get("num_inference_steps", "default") == forwarded
    assert seen["seed"] == 3


def test_a_turbo_adapter_stays_single_time():
    pipeline = _pipeline(warming=False, contract=None)
    video, audio = pipeline._build_schedulers(5)
    assert video.num_inference_steps == 4
    assert pipeline._step_endpoints(video, audio) is None


# -------------------------------------------------- FastVideo FastH3 bundle schedule

FASTH3_RUNGS = (999, 749, 500, 250)


def _bundle_adapter(root: Path) -> Path:
    """Writes a FastH3 bundle's manifest at `root`; returns the path of its dense adapter."""
    manifest = {
        "schema_version": "fasth3-lora-bundle-v1",
        "sampling": {"base_timesteps": list(FASTH3_RUNGS)},
        "variants": [{"adapter_path": "dense-datafree/adapter_model.safetensors"}],
    }
    (root / "adapter_manifest.json").write_text(json.dumps(manifest))
    return root / "dense-datafree" / "adapter_model.safetensors"


def test_a_fasth3_bundle_adapter_reads_its_rungs_from_the_manifest(tmp_path):
    assert bundle_base_timesteps(tmp_path / "dense-datafree" / "adapter_model.safetensors") is None
    adapter = _bundle_adapter(tmp_path)
    assert bundle_base_timesteps(adapter) == FASTH3_RUNGS
    assert bundle_base_timesteps(tmp_path / "other" / "adapter_model.safetensors") is None


def test_a_fasth3_bundle_runs_its_trained_rungs_on_both_modalities(expect_error, tmp_path):
    """FastVideo's `_set_shifted_schedule`: sigma = shift * t / (1 + (shift - 1) * t) at t = rung / 1000,
    then 0. The default grid starts from 1, 0.75 instead: off by 0.001 at the first two rungs."""
    pipeline = _pipeline(warming=False, contract=None, lora_path=_bundle_adapter(tmp_path))
    video, audio = pipeline._build_schedulers(5)
    for scheduler, shift in ((video, VIDEO_SHIFT), (audio, AUDIO_SHIFT)):
        expected = [shift * t / (1 + (shift - 1) * t) for t in (0.999, 0.749, 0.5, 0.25)] + [0.0]
        torch.testing.assert_close(scheduler.sigmas, torch.tensor(expected), rtol=0, atol=1e-6)
    with expect_error(ValueError, "4 forwards"):
        pipeline._build_schedulers(9)
    warm, _ = _pipeline(warming=True, contract=None, lora_path=pipeline.lora_path)._build_schedulers(3)
    assert warm.num_inference_steps == 2


def test_a_hot_swapped_pipeline_takes_its_grid_from_the_adapter_it_holds(tmp_path):
    """ltx-server makes this class from a base pipeline by class assignment and changes `lora_path` on a live
    one; neither runs `__init__`."""
    pipeline = _pipeline(warming=False, contract=None)
    base, _ = MiniMaxH3Pipeline._build_schedulers(pipeline, 5)
    torch.testing.assert_close(pipeline._build_schedulers(5)[0].sigmas, base.sigmas, rtol=0, atol=0)
    pipeline.lora_path = _bundle_adapter(tmp_path)
    swapped, _ = pipeline._build_schedulers(5)
    assert float(swapped.sigmas[0]) == pytest.approx(VIDEO_SHIFT * 0.999 / (1 + (VIDEO_SHIFT - 1) * 0.999))


# -------------------------------------------------- float32 time-embedder fusion

FREQ, HIDDEN, OUT, RANK = 8, 12, 6, 4


def _low_rank(generator, out_features, in_features):
    return {
        "lora_A.weight": torch.randn(RANK, in_features, generator=generator),
        "lora_B.weight": torch.randn(out_features, RANK, generator=generator),
    }


@pytest.fixture
def hyperflow_files(tmp_path):
    generator = torch.Generator().manual_seed(0)
    adapter = {}
    for embedder in ("time_embedder", "endpoint_time_embedder"):
        for linear, (out_features, in_features) in (("linear_1", (HIDDEN, FREQ)), ("linear_2", (OUT, HIDDEN))):
            for slot, tensor in _low_rank(generator, out_features, in_features).items():
                adapter[f"transformer.{embedder}.{linear}.{slot}"] = tensor
    # A block target in bfloat16, which the time-embedder fold must leave to the bfloat16 merge in
    # `_read_transformer_state`.
    adapter["transformer.transformer_blocks.0.attn.to_out.0.lora_A.weight"] = torch.randn(RANK, 16).bfloat16()
    adapter["transformer.transformer_blocks.0.attn.to_out.0.lora_B.weight"] = torch.randn(16, RANK).bfloat16()
    adapter_path = tmp_path / "hyperflow.safetensors"
    save_file(adapter, str(adapter_path), metadata=_metadata(lora_alpha="2", lora_rank=str(RANK)))

    checkpoint = {
        "time_embedder.linear_1.weight": torch.randn(HIDDEN, FREQ, generator=generator),
        "time_embedder.linear_1.bias": torch.randn(HIDDEN, generator=generator),
        "time_embedder.linear_2.weight": torch.randn(OUT, HIDDEN, generator=generator),
        "time_embedder.linear_2.bias": torch.randn(OUT, generator=generator),
        "proj_in.weight": torch.randn(4, 4, generator=generator),
    }
    weights_dir = tmp_path / "MiniMax-H3"
    (weights_dir / "transformer").mkdir(parents=True)
    save_file(checkpoint, str(weights_dir / "transformer" / "diffusion_pytorch_model.safetensors"))
    return adapter_path, adapter, weights_dir, checkpoint


def test_host_deltas_cover_only_the_time_embedders_at_alpha_over_rank(hyperflow_files):
    adapter_path, adapter, _, _ = hyperflow_files
    deltas = h3_host_deltas(str(adapter_path), HYPERFLOW_HOST_PREFIXES, scale=0.5)
    assert sorted(deltas) == sorted(
        f"{embedder}.{linear}.weight"
        for embedder in ("time_embedder", "endpoint_time_embedder")
        for linear in ("linear_1", "linear_2")
    )
    key = "transformer.endpoint_time_embedder.linear_2"
    expected = 0.5 * (2 / RANK) * (adapter[f"{key}.lora_B.weight"] @ adapter[f"{key}.lora_A.weight"])
    delta = deltas["endpoint_time_embedder.linear_2.weight"]
    assert delta.dtype == torch.float32
    assert torch.equal(delta, expected)


def test_both_embedders_start_from_the_base_weights_with_their_own_delta(hyperflow_files):
    adapter_path, _, weights_dir, checkpoint = hyperflow_files
    pipeline = object.__new__(MiniMaxH3TurboPipeline)
    pipeline.lora_path = adapter_path
    pipeline.lora_strength = 1.0
    pipeline.weights_dir = weights_dir
    pipeline.transformer_subfolder = "transformer"

    states = pipeline._fused_time_embedder_states()
    deltas = h3_host_deltas(str(adapter_path), HYPERFLOW_HOST_PREFIXES)
    assert sorted(states) == ["endpoint_time_embedder", "time_embedder"]
    for embedder, state in states.items():
        for key, value in state.items():
            base = checkpoint[f"time_embedder.{key}"]
            expected = base + deltas[f"{embedder}.{key}"] if key.endswith("weight") else base
            assert value.dtype == torch.float32
            assert torch.equal(value, expected), f"{embedder}.{key}"
    # Seeded from one base, adapted apart: the endpoint embedder is not the base embedder.
    assert not torch.equal(
        states["time_embedder"]["linear_1.weight"], states["endpoint_time_embedder"]["linear_1.weight"]
    )
    # The fold must not write back into the base it read.
    assert torch.equal(
        pipeline._read_checkpoint_tensors(["time_embedder.linear_1.weight"])["time_embedder.linear_1.weight"],
        checkpoint["time_embedder.linear_1.weight"],
    )


def test_an_adapter_missing_an_embedder_target_is_refused(hyperflow_files, tmp_path, expect_error):
    adapter_path, adapter, weights_dir, _ = hyperflow_files
    partial = {k: v for k, v in adapter.items() if "endpoint_time_embedder.linear_2" not in k}
    partial_path = tmp_path / "partial.safetensors"
    save_file(partial, str(partial_path), metadata=_metadata())
    pipeline = object.__new__(MiniMaxH3TurboPipeline)
    pipeline.lora_path = partial_path
    pipeline.lora_strength = 1.0
    pipeline.weights_dir = weights_dir
    pipeline.transformer_subfolder = "transformer"
    with expect_error(RuntimeError, "endpoint_time_embedder.linear_2.weight"):
        pipeline._fused_time_embedder_states()
