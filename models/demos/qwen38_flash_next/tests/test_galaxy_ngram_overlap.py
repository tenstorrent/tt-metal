"""TEN-39: Validate two-layer N-gram lookup overlap on Galaxy hardware."""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests import test_galaxy_decoder_layer as base
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.ngram_overlap import forward_with_ngram_overlap

TT_CCL = base.TT_CCL


@pytest.mark.timeout(5400)
@base.parametrize_galaxy()
@torch.no_grad()
def test_galaxy_ngram_two_layer_overlap(mesh_device):
    """Compare sequential and overlapped execution of layers 0 and 1."""

    args = base._args(mesh_device)
    cfg = base.ref.text_config(
        num_experts=base.N_EXPERTS,
        ngram_vocab_size_base=base.ref.TEST_NGRAM_VOCAB_BASE,
    )

    ple_idx = min(args.ple_layer_ids)
    prev_idx = ple_idx - 1

    assert prev_idx >= 0, "PLE must have a preceding decoder layer"

    hf_prev = base.ref.decoder_layer(cfg, prev_idx)
    hf_ple = base.ref.decoder_layer(cfg, ple_idx)

    ccl = TT_CCL(mesh_device)

    layer0 = Qwen38FlashNextDecoderLayer(
        mesh_device,
        args,
        base.ref.state_dict(hf_prev),
        prev_idx,
        ccl,
    )

    layer1 = Qwen38FlashNextDecoderLayer(
        mesh_device,
        args,
        base.ref.state_dict(hf_ple),
        ple_idx,
        ccl,
        ngram=base._ngram(mesh_device, cfg, hf_ple),
    )

    seq_len = 32
    h, ids = base._inputs(
        mesh_device.shape[0],
        seq_len,
        cfg,
        seed=39,
    )

    rope = {}
    if not layer0.is_linear or not layer1.is_linear:
        rope["cos"], rope["sin"] = base.rot_mats_prefill(
            mesh_device,
            args.rope_head_dim,
            seq_len,
            args.rope_theta,
        )

    def synchronize():
        # Materialize device work before recording latency.
        ttnn.synchronize_device(mesh_device)

    def run_sequential():
        layer0.reset_state()
        layer1.reset_state()

        h_tt = base._upload_rows(mesh_device, h[:, None, :seq_len])

        start = time.perf_counter()

        out0 = layer0.forward(
            h_tt,
            mode="prefill",
            **({} if layer0.is_linear else rope),
        )

        # Synchronous lookup: no layer-0 overlap.
        pending = layer1.ngram.start_lookup(
            ids,
            previous_context=layer1.ple_state.token_context,
        )
        pending.result()

        out1 = layer1.forward(
            out0,
            mode="prefill",
            ple_input_ids=ids,
            pending_ngram=pending,
            **({} if layer1.is_linear else rope),
        )

        synchronize()
        elapsed = time.perf_counter() - start

        ttnn.deallocate(h_tt)
        ttnn.deallocate(out0)
        return out1, elapsed

    def run_overlap():
        layer0.reset_state()
        layer1.reset_state()

        h_tt = base._upload_rows(mesh_device, h[:, None, :seq_len])

        start = time.perf_counter()

        out = forward_with_ngram_overlap(
            layer0,
            layer1,
            h_tt,
            ids,
            mode="prefill",
            layer0_kwargs={} if layer0.is_linear else rope,
            ple_kwargs={} if layer1.is_linear else rope,
        )

        synchronize()
        elapsed = time.perf_counter() - start

        ttnn.deallocate(h_tt)
        return out, elapsed

    sequential_out, sequential_s = run_sequential()
    overlap_out, overlap_s = run_overlap()

    sequential_cpu = base.per_device(mesh_device, sequential_out)
    overlap_cpu = base.per_device(mesh_device, overlap_out)

    assert len(sequential_cpu) == len(overlap_cpu)

    for expected, actual in zip(sequential_cpu, overlap_cpu):
        torch.testing.assert_close(
            actual.float(),
            expected.float(),
            rtol=0.02,
            atol=0.02,
        )

    print(
        f"TEN-39 Galaxy prefill S={seq_len}: "
        f"sequential={sequential_s * 1000:.3f} ms, "
        f"overlap={overlap_s * 1000:.3f} ms, "
        f"speedup={sequential_s / overlap_s:.3f}x"
    )

    ttnn.deallocate(sequential_out)
    ttnn.deallocate(overlap_out)
