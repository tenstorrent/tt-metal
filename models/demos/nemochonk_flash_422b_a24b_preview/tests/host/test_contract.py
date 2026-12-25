# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import struct
from collections import Counter
from pathlib import Path

import pytest
import torch

from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_real_counts
from models.demos.common.prefill.prefill_chunk import (
    PrefillChunk,
    decode_forward_metadata,
    pack_forward_metadata,
    pad_chunks,
)
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config, normalize
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import fp8_roundtrip, stable_topk
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import dequantize_mxfp4
from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import _owner_index, _projection_tiles
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import DEPTH, FlashStage


@pytest.fixture(scope="module")
def cfg():
    return load_config((Path(__file__).resolve().parents[1] / "fixtures"))


@pytest.mark.parametrize("width", [1, 4])
def test_stage_moe_placement(cfg, width):
    top, bottom = (FlashStage.build(cfg, i, forward_chunks=width, users=16) for i in (0, 1))
    assert top.combine_landing is None
    assert bottom.combine_landing == ("shared_flat_cores" if width == 1 else None)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("width", [1, 4])
def test_balanced_slots_follow_stage_allocation(cfg, monkeypatch, rank, width):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    stage = FlashStage.build(cfg, rank, forward_chunks=width, users=16)
    assert stage.balance_experts("projected") == (width == 1)
    for enable in (False, True):
        monkeypatch.setattr(FlashConfig, "BALANCE_F1_EXPERTS", enable)
        assert stage.balance_experts("projected") == (enable and width == 1)
        assert not stage.balance_experts(None)
        assert not stage.balance_experts("half-w1")


def test_gdp_projection_order(cfg, expect_error):
    layout = FlashStage.build(cfg, 0, forward_chunks=1, users=16).layout
    indices = _owner_index(layout)
    keep, columns = _projection_tiles(indices)
    assert len(columns) == 12 * 704 // 32
    assert keep.sum().item() == 10 * 704
    # Independently reconstruct every projected channel in Q/K/V order.
    channels = torch.arange(len(columns) * 32) + 1
    projected = torch.zeros(8448, dtype=channels.dtype)
    projected[:7040] = channels[keep]
    projected[7040:7936] = -1
    assert torch.equal(projected.view(-1, 32)[columns].flatten(), torch.where(keep, channels, 0))
    indices[0, 1, 0] = 40
    with expect_error(ValueError, "head order"):
        _projection_tiles(indices)


def test_native_schedule(cfg, expect_error):
    assert Counter(cfg["ffn_layer_types"]) == {"moe": 36, "none": 12, "dense": 4}
    assert [n for pair in cfg["block_sublayer_indices"] for n in pair if n is not None] == list(range(92))
    p = json.loads(((Path(__file__).resolve().parents[1] / "fixtures") / "params.json").read_text())
    p["hybrid_layer_pattern"] = p["hybrid_layer_pattern"][:-1]
    with expect_error(ValueError, "Unexpected Flash sublayer schedule"):
        normalize(p)


@pytest.mark.parametrize("rank", [0, 1])
def test_stage(cfg, rank, expect_error):
    s = FlashStage.build(cfg, rank, forward_chunks=1, users=16)
    assert [s.completion(i)[0] for i in range(26)] == list(range(26 * rank, 26 * (rank + 1)))
    assert [s.schedule.kv_slot(i) for i in range(26) if s.schedule.local_is_mla(i)] == list(range(6))
    assert s.completion(25)[1] == (2, 3)
    assert s.token_slots() == 16
    for width in (1, 4):
        for users in (0, 17):
            with expect_error(ValueError, "1 to 16 user slots"):
                FlashStage.build(cfg, rank, forward_chunks=width, users=users)
    packed = FlashStage.build(cfg, rank, forward_chunks=4, users=16)
    assert packed.token_slots() == 17 and packed.layout.slots == 16
    assert packed.for_width(4) is packed
    assert packed.for_width(1).layout is packed.layout
    assert packed.for_width(1).forward_chunks == 1
    assert s.gdp_placement((12, 10)) == "single"
    assert s.gdp_placement((11, 10)) == "standard"
    assert s.gdp_placement((12, 9)) == "standard"
    assert packed.gdp_placement((12, 10)) == "standard"
    assert s.pin_two_experts(routed_bf8=False)
    assert not s.pin_two_experts(routed_bf8=True)
    assert not packed.pin_two_experts(routed_bf8=False)
    assert not packed.pin_two_experts(routed_bf8=True)
    with expect_error(ValueError, "Unsupported forward width"):
        s.for_width(4)
    with expect_error(ValueError, "Unsupported forward width"):
        packed.for_width(2)
    layout = s.layout
    assert layout.rows == 66560 and layout.padded_extent == 1064960
    addresses = {layout.kv_record(0, p) for p in range(0, DEPTH, 32)}
    assert len(addresses) == DEPTH // 32
    assert addresses.isdisjoint(layout.kv_record(1, p) for p in range(0, DEPTH, 32))
    for p in range(0, DEPTH, 32):
        row, col, bank, index = layout.kv_record(15, p)
        assert (row, col) == (p // 640 % 4, p % 640 // 160)
        assert index * 8 + bank == 15 * (layout.rows // 32) + 5 * (p // 2560) + (p % 160) // 32
    with expect_error(ValueError, "Invalid KV record"):
        layout.kv_record(0, DEPTH)
    assert Counter(layout.head_owner(h)[0] for h in range(40)) == {0: 12, 1: 12, 2: 8, 3: 8}
    for kind, width in [("kda_recurrent", 2), ("kda_convolution", 11)]:
        owned = {}
        for row in range(4):
            for col in range(4):
                for segment, shard in layout.geo.local_segments(kind, row, col):
                    assert segment not in owned
                    lane, part = divmod(shard, width)
                    assert layout.head_owner(segment // width) == (row, col, lane)
                    assert segment % width == part
                    owned[segment] = (row, col, shard)
        assert sorted(owned) == list(range(40 * width))
        assert len(set(owned.values())) == len(owned)


@pytest.mark.parametrize("width,live", [(1, 1), (4, 1), (4, 2), (4, 3), (4, 4)])
def test_rotations(cfg, width, live):
    stage = FlashStage.build(cfg, 0, forward_chunks=width, users=16)
    assert stage.token_slots() == 16 + (width == 4)
    for offset in range(0, 2560, 32):
        starts = [offset + 32 * i for i in range(width)]
        tokens = [range(s, s + 2560) for s in starts]
        chunks = pad_chunks([PrefillChunk(i, s, s + 641) for i, s in enumerate(starts[:live])], width)
        updated = stage.validate_forward(chunks, prefix_lengths=dict(enumerate(starts[:live])))
        assert updated == {i: s + 641 for i, s in enumerate(starts[:live])}
        raw = pack_forward_metadata(chunks, width)
        assert len(raw) == {1: 12, 4: 56}[width]
        assert decode_forward_metadata(list(struct.unpack("<" + "i" * (len(raw) // 4), raw)), width) == chunks
        packed = pack_forward_tokens(tokens, starts, 4)
        for i, s in enumerate(starts):
            counts = rotated_chunk_real_counts(s, 641, 4, 640)
            for row in range(4):
                lo = (row * width + i) * 640
                want = [p for p in tokens[i] if p // 640 % 4 == row]
                assert packed[lo : lo + 640] == want and counts[row] == sum(p < s + 641 for p in want)


def test_forward_guards(cfg, expect_error):
    stage = FlashStage.build(cfg, 1, forward_chunks=4, users=16)
    prefix = {2: 0, 4: DEPTH - 32}
    run = [PrefillChunk(2, i * 2560, (i + 1) * 2560) for i in range(3)]
    last = PrefillChunk(4, DEPTH - 32, DEPTH)
    assert stage.validate_forward(run + [last], prefix_lengths=prefix) == {2: 7680, 4: DEPTH}
    for chunks in (
        [last, run[0], last],
        [run[1]],
        [PrefillChunk(2, 0, 0)],
        [PrefillChunk(2, 0, 2561)],
        [PrefillChunk(2, 1, 32)],
        [PrefillChunk(4, DEPTH - 32, DEPTH + 1)],
        [PrefillChunk(16, 0, 1)],
        [PrefillChunk(1, 0, 1)],
        [run[0], PrefillChunk(1, 1, 1)],
    ):
        with expect_error(ValueError, "(?i)slot|chunk|prefix|start|inactive|overflow"):
            stage.validate_forward(pad_chunks(chunks, 4), prefix_lengths=prefix)
    assert prefix == {2: 0, 4: DEPTH - 32}


def test_precision(expect_error):
    pk = torch.tensor([[0x21, 0x9F] * 16], dtype=torch.uint8)
    scales = torch.tensor([[127, 128]], dtype=torch.uint8)
    want = torch.tensor([[0.5, 1.0, -6.0, -0.5] * 8 + [1.0, 2.0, -12.0, -1.0] * 8])
    torch.testing.assert_close(dequantize_mxfp4(pk, scales, torch.float32), want)
    scales[0, 0] = 255
    with expect_error(ValueError, "Invalid E8M0 scale"):
        dequantize_mxfp4(pk, scales)


def test_tie_selection():
    for width in (6, 12, 2049, 2560):
        scores = torch.zeros(2, width)
        scores[:, 3] = 1
        scores[:, 6:] = -torch.inf
        assert stable_topk(scores, 3).tolist() == [[0, 1, 3]] * 2


def test_fp8_storage(expect_error):
    values = torch.zeros(4, 128)
    values[:, 0] = torch.tensor([448, 449, 896, 0])
    values[:3, 1] = 2**-9
    rounded = fp8_roundtrip(values.flatten()).reshape_as(values)
    assert rounded[:, 0].tolist() == [448, 448, 896, 0]
    assert rounded[:, 1].tolist() == [2**-9, 0, 0, 0]
    assert torch.equal(rounded, -fp8_roundtrip(-values))
    with expect_error(ValueError, "Invalid FP8 group"):
        fp8_roundtrip(torch.zeros(127))
    with expect_error(ValueError, "Invalid FP8 group"):
        fp8_roundtrip(values, -1)


def test_flash_moe_config_and_fabric(cfg, monkeypatch):
    import ttnn
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params
    from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_dims, moe_block_fabric_payload

    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    dims, activation = moe_block_dims(get_adapter("mistral_5_flash"))
    assert dims.emb_dim == cfg["hidden_size"]
    assert dims.latent_dim == cfg["moe_latent_size"]
    assert dims.latent_norm and dims.norm_eps == pytest.approx(cfg["rms_norm_eps"])
    assert dims.num_experts == cfg["n_routed_experts"]
    assert dims.top_k == cfg["num_experts_per_tok"]
    assert dims.router.route_scale == pytest.approx(cfg["routed_scaling_factor"])
    assert dims.router.score_func == ttnn._ttnn.operations.experimental.moe_block.RouterScoreFunc.SigmoidLogitBias
    assert cfg["router_bias_space"] == "logit"
    assert dims.routed_expert_hidden_dim == dims.shared_expert_hidden_dim == cfg["moe_intermediate_size"]
    assert activation == "relu2_softcap"
    assert (
        dims.routed_expert_activation.limit == dims.shared_expert_activation.limit == cfg["activation_tanh_clamp_scale"]
    )
    payload = model_fabric_payload("mistral_5_flash")
    assert moe_block_fabric_payload(dims.latent_dim, 0) == 4096
    assert payload == model_fabric_payload("kimi_k3_1") == 7232
    params = torus_x_device_params(fabric_payload_size=payload)
    assert params["fabric_config"] == ttnn.FabricConfig.FABRIC_2D_TORUS_X
    assert params["fabric_router_config"].max_packet_payload_size_bytes == payload


@pytest.mark.parametrize("rank", [0, 1])
def test_all_block_sweep(cfg, rank):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.block_limits import TRACE_US, block_cases

    jobs = list(block_cases(cfg, rank))
    assert len(set(jobs)) == len(jobs)
    assert Counter(k for k, _ in jobs) == {"ffn": 2, "moe": 18, "gdp": 20, "dsa": 6}
    assert sum(len(TRACE_US[k]) if k in {"gdp", "dsa"} else 1 for k, _ in jobs) == 84
    assert [i for k, i in jobs if k in {"gdp", "dsa"}] == list(range(rank * 26, (rank + 1) * 26))
    assert [i for k, i in jobs if k == "ffn"] == ([50, 51] if rank else [0, 1])
    for k, i in jobs:
        assert i // 26 == rank
        if k == "dsa":
            assert cfg["layer_types"][i] == "deepseek_sparse_attention"
        elif k == "moe":
            assert cfg["ffn_layer_types"][i] == "moe"


def test_moe_layer_sweep(cfg):
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import moe_layers

    top, bottom = (moe_layers(cfg, rank) for rank in (0, 1))
    assert len(top) == len(bottom) == 18
    assert top + bottom == moe_layers(cfg)
    assert top[0] == 3 and top[-1] == 25 and bottom[0] == 27 and bottom[-1] == 49
    assert set(top).isdisjoint(bottom)
