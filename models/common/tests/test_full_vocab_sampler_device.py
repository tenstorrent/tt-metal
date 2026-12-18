# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay the shared sampling traces with synthetic LM head output."""

from types import SimpleNamespace

import pytest
import torch
from ttnn._full_vocab_sampling import SamplingState

import ttnn
from models.common.sampling import SamplingGenerator, SamplingParams, format_sampling_params


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param((1, 1), {"trace_region_size": 32_000_000}, id="tp1"),
        pytest.param((1, 2), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp2"),
        pytest.param((1, 4), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp4"),
        pytest.param((1, 8), {"trace_region_size": 32_000_000, "fabric_config": ttnn.FabricConfig.FABRIC_1D}, id="tp8"),
    ],
    indirect=True,
)
def test_full_vocab_sampler_device(mesh_device):
    """Refresh BFP8 logits in L1 and verify the shared token feedback on every chip."""
    if not SamplingState.supports_device(mesh_device):
        pytest.skip("Full-vocabulary sampling requires a supported mesh")

    vocab = 128256
    shard = ttnn.ShardTensorToMesh(mesh_device, dim=3) if mesh_device.get_num_devices() > 1 else None
    scores = torch.zeros((1, 1, 32, vocab))
    logits = ttnn.from_torch(
        scores,
        device=mesh_device,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=shard,
    )
    feedback = ttnn.from_torch(
        torch.zeros((1, 1, 1, 32), dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    args = SimpleNamespace(
        cluster_shape=tuple(mesh_device.shape),
        vocab_size=vocab,
        padded_vocab_size=vocab,
        max_batch_size=32,
        max_top_k=32,
        sampling_all_gather_axis=1,
        salt_duplicate_seeds=False,
    )
    sampler = SamplingGenerator(args=args, mesh_device=mesh_device, tt_ccl=None)
    sampler.enable_full_vocab_sampling()
    full = sampler.tt_sampling.ttnn_sampler

    # Seed 40 gives these first two draws in the TTNN counter generator.
    # Four groups of equal BF16 logits have distinct weights. For k=65
    # the entire third group survives the tie at the cutoff.
    draws = [0.9801436183042824, 0.8193431561812758]
    levels = torch.tensor([1.0, 0.875, 0.75, 0.625]).repeat_interleave(32)
    try:
        for step, k in enumerate((64, 64, 0, 0, 65, 64, 64, 0, 64, 0), start=1):
            left, right = step, vocab - step
            scores.fill_(-128)
            scores[0, 0, 0, left] = 8.0
            scores[0, 0, 1, :128] = levels
            scores[0, 0, 3, right] = 8.0
            host = ttnn.from_torch(scores, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
            ttnn.copy_host_to_device_tensor(host, logits)
            # Reuse both captured programs with a nonzero cutoff, then clear it.
            # Only the highest group survives a 0.95 threshold.
            overrides = {"min_p": [0.0, 0.95, 0.0, 0.0]} if step in (7, 8) else {}
            params = SamplingParams(temperature=[0.0, 1.0, 0.0, 1.0], top_k=[1, k, 1, 32], top_p=1.0, **overrides)
            reload = step not in (2, 4)
            sampler.apply_decode_state([params], reload_sampling_params=reload, reset_sampling_state=step == 1)
            full.prepare([40] * 32 if reload else None, [0, 1, 3])
            output, log_probs = sampler.sample(logits, tt_out_tok=feedback, enable_trace=True)
            ttnn.synchronize_device(mesh_device)
            assert output is feedback and log_probs is None
            assert full.state.short == (k == 64)
            weights = levels[: {64: 64, 65: 96, 0: 128}[k]].double().exp()
            cutoff = 0.95 if overrides else 0.0
            cdf = weights[weights >= cutoff * weights.max()].cumsum(0)
            selected = int(torch.searchsorted(cdf, cdf[-1] * draws[0 if reload else 1]))
            assert (selected < 32) == bool(overrides)
            for device_tokens in ttnn.get_device_tensors(output):
                assert ttnn.to_torch(device_tokens).flatten().tolist() == [left, selected, 0, right] + [0] * 28
            for device_controls in ttnn.get_device_tensors(full.state.controls):
                controls = ttnn.to_torch(device_controls).reshape(-1, 16)
                count = 1 if reload else 2
                assert controls[:32, 5].tolist() == [0, count, 0, count] + [0] * 28
                assert controls[:32, 13].tolist() == [0] * 32
        assert len(sampler._trace_states) == 2

        # Direct users can reset controls without going through a model adapter.
        for traced, k in ((False, 65), (True, 64)):
            direct = SamplingParams(temperature=[1.0] * 32, top_p=1.0, top_k=k)
            sampler.reset_sampling_params(format_sampling_params(direct, 32, clamp_top_k=False))
            sampler.sample(logits, tt_out_tok=feedback, enable_trace=traced)
            ttnn.synchronize_device(mesh_device)
            assert full.state.short == (k == 64)
            for device_controls in ttnn.get_device_tensors(full.state.controls):
                controls = ttnn.to_torch(device_controls).reshape(-1, 16)
                assert controls[:32, 5].tolist() == [1] * 32

        # A prefill with a smaller k still uses the general program so an
        # outer prefill trace can replay with unrestricted requests later.
        params = SamplingParams(temperature=[0.0, 1.0], top_k=[1, 64], top_p=1.0, seed=[421, 421])
        sampler.apply_prefill_state(
            sampling_params=format_sampling_params(params, 32, clamp_top_k=False),
            prompt_tokens=None,
            empty_slots=[0, 1],
            replicate_seeds=False,
        )
        assert not full.state.short
        output, _ = sampler.sample(logits, enable_trace=False)
        ttnn.synchronize_device(mesh_device)
        for device_tokens in ttnn.get_device_tensors(output):
            ids = ttnn.to_torch(device_tokens).flatten().tolist()
            assert ids[0] == left and 0 <= ids[1] < 64 and ids[2:] == [0] * 30

        if mesh_device.get_num_devices() == 8:
            # Exercise the plugin's logprobs=0 route. Put the entire candidate
            # set on the last shard and compute the score at the actual global ID.
            scores.fill_(-128)
            scores[..., -128:] = levels
            host = ttnn.from_torch(scores, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=shard)
            ttnn.copy_host_to_device_tensor(host, logits)
            reference = scores[0, 0].log_softmax(dim=-1)
            for k in (64, 65, 0):
                for report in (False, True):
                    params = SamplingParams(
                        temperature=[1.0] * 32, top_k=k, top_p=1.0, enable_log_probs=report, num_logprobs=0
                    )
                    sampler.reset_sampling_params(format_sampling_params(params, 32, clamp_top_k=False))
                    full.prepare(list(range(32)), None)
                    output, log_probs = sampler.sample(logits, tt_out_tok=feedback, enable_trace=True)
                    ttnn.synchronize_device(mesh_device)
                    ids = ttnn.to_torch(ttnn.get_device_tensors(output)[0]).flatten().long()
                    assert torch.all((ids >= vocab - 128) & (ids < vocab))
                    if not report:
                        assert log_probs is None
                        without_scores = ids.clone()
                    else:
                        assert torch.equal(ids, without_scores)
                        expected = reference[torch.arange(32), ids]
                        for replica in ttnn.get_device_tensors(log_probs):
                            actual = ttnn.to_torch(replica).flatten().float()
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0.06)
    finally:
        sampler.reset_trace()
