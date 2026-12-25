# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 over a full dynamic window, including chip and history boundaries."""

import json
import os
from pathlib import Path
from statistics import median

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.deepseek_v41.identity import FlashCheckpoint
from models.demos.deepseek_v3_d_p.tests.flash41.payload import build_payload, gather_rows, read_shards
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep, recorded_call
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.attention import FlashAttention
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.input import FlashInput
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.norm import TtLocalRmsNorm
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.output import TtV41Output
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import FlashAngles
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.slot_storage import DEPTH, SlotStorage
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import declared_seq_shard_factor
from tt_py_test_utils_common.realtime_profiler_utils import profile_realtime_program, require_realtime_profiler
from tt_py_test_utils_common.utility_functions import skip_with_llk_assert, skip_with_watcher


def test_output_projection_weights():
    wo_a = torch.linspace(-1, 1, 64 * 512).reshape(64, 512)
    wo_b = torch.linspace(-1, 1, 96 * 64).reshape(96, 64)
    output = TtV41Output(None, wo_a=wo_a, wo_b=wo_b, o_groups=2)
    grouped = wo_a.reshape(1, 2, 32, 512).transpose(-2, -1)
    for weight, expected in ((output.wo_a, grouped), (output.wo_b, wo_b.T)):
        assert weight.dtype == ttnn.bfloat16 and weight.layout == ttnn.TILE_LAYOUT
        assert torch.equal(ttnn.to_torch(weight), expected.bfloat16())
    assert isinstance(output.compute, ttnn.types.BlackholeComputeKernelConfig)
    assert output.compute.math_fidelity == ttnn.MathFidelity.HiFi4
    assert not output.compute.math_approx_mode
    assert output.compute.fp32_dest_acc_en
    assert not output.compute.packer_l1_acc


def test_query_head_order_and_rotation(device):
    """A one-hot token selects its own projected row. Odd rows rotate only the final 64 channels."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.index_query import TtV41IndexQuery
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.query import TtV41Query
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    eye = torch.eye(64)
    x = eye.reshape(1, 1, 64, 64)
    sin = (torch.arange(64) % 2).float().reshape(1, 1, 64, 1).expand(1, 1, 64, 64)
    rope = TtV41RoPE(upload(torch.cat([1 - sin, sin], dim=-1)), upload(get_rot_transformation_mat()))
    rng = torch.Generator().manual_seed(34)

    def projection(heads, width):
        rows = torch.randint(-31, 32, (heads, 64, width), generator=rng).float()
        rows[..., ::16] = 16  # Every BFP4 group has peak in [16, 32), hence step 4.
        weight = rows.permute(0, 2, 1).reshape(heads * width, 64)
        expected = rows.clone()
        expected[:, 1::2, -64::2] = -rows[:, 1::2, -63::2]
        expected[:, 1::2, -63::2] = rows[:, 1::2, -64::2]
        return weight, expected.unsqueeze(0)

    # The RMS of each one-hot row is 1/8, so the learned scale restores the input.
    wq, expected = projection(2, 512)
    query = TtV41Query(
        device,
        wq_a=eye,
        q_norm=torch.full((64,), 1 / 8),
        wq_b=wq,
        wkv=wq[:512],
        kv_norm=torch.ones(512),
        norm_eps=1e-20,
        index_owner=True,
    )
    latent, q, _ = query(upload(x), rope)
    assert torch.equal(ttnn.to_torch(latent), x)
    scaled = ttnn.to_torch(
        ttnn.from_torch(x.float() * 512**-0.5, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    ).amax()
    assert torch.equal(ttnn.to_torch(q), (expected.float() * scaled).bfloat16())

    wi, expected = projection(32, 128)
    scores = torch.randint(-127, 128, (32, 64), generator=rng).float()
    index = TtV41IndexQuery(device, wq_b=wi, weights_proj=scores)
    q, weights = index(latent, upload(-x), rope)
    assert torch.equal(ttnn.to_torch(q), (expected / 4).round().clamp(-7, 7) * 4)
    assert torch.equal(ttnn.to_torch(weights), -scores.T.reshape(1, 1, 64, 32) / 64)


@pytest.mark.parametrize("groups, k, n", [(1, 1280, 32768), (8, 4096, 1024), (1, 6144, 25600)])
def test_banked_projection(device, groups, k, n, expect_error):
    """Read every output column and every K tile through the actual bank and group layout."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.projection import upload_banked_projection

    x = torch.zeros(1, groups, 160, k, dtype=torch.bfloat16)
    rows = torch.arange(160)
    pick = rows % (k // 32) * 32 + rows % 32
    x[:, :, rows, pick] = 1
    # Integers of this size are exact even when a face row shares one exponent.
    rng = torch.Generator().manual_seed(17)
    w = torch.randint(-16, 16, (groups, n, k), dtype=torch.int8, generator=rng)
    selected = w[:, :, pick]
    if k // 32 > 160:
        # Engram has 192 K tiles. Select one extra tile in each of the first 32 rows.
        tail = torch.arange(160, k // 32) * 32
        x[:, :, rows[: len(tail)], tail] = 1
        selected[:, :, : len(tail)] += w[:, :, tail]
    expected = selected.permute(2, 0, 1).reshape(1, 1, 160, groups * n).float()
    weight = upload_banked_projection(device, w[0] if groups == 1 else w[None])
    memory = ttnn.DRAM_MEMORY_CONFIG if groups == 1 else ttnn.L1_MEMORY_CONFIG
    for dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        activation = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype, memory_config=memory)
        out_dtype = ttnn.bfloat16 if groups == 1 else dtype
        y = ttnn.experimental.deepseek_prefill.banked_projection(activation, weight, dtype=out_dtype)
        assert y.dtype == out_dtype and y.memory_config() == memory
        assert torch.equal(ttnn.to_torch(y).float(), expected)
    transposed = ttnn.from_torch(
        x, device=device, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile((32, 32), transpose_tile=True), memory_config=memory
    )
    with expect_error(RuntimeError, "non-transposed 32x32 tiles"):
        ttnn.experimental.deepseek_prefill.banked_projection(transposed, weight)
    with expect_error(RuntimeError, "BFP8_B weight"):
        ttnn.experimental.deepseek_prefill.banked_projection(activation, activation)


def test_grouped_inverse_output(device):
    """Read both ends of every head through WO-A and an identity WO-B."""
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.rope import TtV41RoPE
    from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    # Alternate identity and quarter turns so row order and inverse direction matter.
    sin = (torch.arange(160) % 2).float().reshape(1, 1, 160, 1).expand(1, 1, 160, 64)
    rope = TtV41RoPE(upload(torch.cat([1 - sin, sin], dim=-1)), upload(get_rot_transformation_mat()))
    x = (torch.arange(4 * 160 * 512) % 251 + 1).reshape(1, 4, 160, 512).bfloat16()
    pick = torch.cat([torch.arange(16), torch.arange(496, 512)])
    projection = torch.eye(1024)[torch.cat([pick, 512 + pick])]
    op = TtV41Output(device, wo_a=projection.repeat(2, 1), wo_b=torch.eye(128), o_groups=2)
    actual = ttnn.to_torch(op(upload(x), rope))

    want = x[..., pick]
    want[:, :, 1::2, 16::2] = x[:, :, 1::2, 497::2]
    want[:, :, 1::2, 17::2] = -x[:, :, 1::2, 496::2]
    assert torch.equal(actual, want.transpose(1, 2).reshape(1, 1, 160, 128))


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=128 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_layer_zero_attention(mesh_device):
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires Flash checkpoint and native last chunk")
    weights = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    weights.verify_revision()
    d = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    tokens = torch.tensor(json.loads((d.parent / "metadata.json").read_text())["token_ids"])
    assert len(tokens) == 56320 and d.name == "chunk_10"
    mesh = mesh_device
    storage = SlotStorage(mesh, 2, len(tokens))
    stage = FlashInput(storage)
    embedding = ttnn.from_torch(
        weights.load("embed.weight")["embed.weight"], device=mesh, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    angle = FlashAngles(mesh, len(tokens), theta=10000)
    name = "layers.0.attn_norm.weight"
    norm = TtLocalRmsNorm(mesh, weight=weights.load(name)[name].bfloat16(), norm_eps=weights.text["rms_norm_eps"])
    op = FlashAttention(mesh, weights, 0, storage)
    assert op.query.wq_kv.dtype == op.query.wq_b.dtype == ttnn.bfloat8_b
    assert op.query.compute.math_fidelity == ttnn.MathFidelity.HiFi2
    assert op.query.compute.fp32_dest_acc_en
    assert op.sdpa_compute.math_fidelity == ttnn.MathFidelity.HiFi2
    assert op.output.wo_a.dtype == op.output.wo_b.dtype == ttnn.bfloat8_b
    assert op.output.compute.math_fidelity == ttnn.MathFidelity.HiFi2
    assert op.output.compute.fp32_dest_acc_en
    for w in (op.query.wq_b, op.output.wo_a):
        assert w.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    start = 51200
    cache = torch.zeros((1, 1, 2 * DEPTH, 512), dtype=torch.bfloat16)
    with safe_open(d.parent / "kv_cache" / "layer_0_at_51200.safetensors", framework="pt") as f:
        previous = f.get_tensor("window_kv_cache_layer_0").reshape(128, 512)
        cache[0, 0, torch.arange(start - 128, start) % DEPTH] = previous.bfloat16()
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(cache, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), op.window.cache
    )

    def request(slot, lo, hi):
        return build_payload(mesh, PrefillChunk(slot, lo, hi), 0, prompt=tokens, capacity=len(tokens))[:2]

    ids, meta = [ttnn.to_device(t, mesh) for t in request(0, start, len(tokens))]

    def forward():
        local, positions, _ = stage(ids, meta)
        x = ttnn.embedding(local, embedding, layout=ttnn.TILE_LAYOUT)
        return op(norm(ttnn.unsqueeze_to_4D(x)), angle(positions), meta)

    for _ in range(2):
        forward()
    with recorded_call(mesh, forward) as (trace, out):
        for slot, lo, hi in ((1, 0, 5120), (1, 32, 241), (0, start, len(tokens))):
            for src, dst in zip(request(slot, lo, hi), (ids, meta), strict=True):
                ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            indices = read_shards(op.window.indices).reshape(5120, 128)
            positions = torch.arange(lo, hi // 64 * 64)[:, None]
            cols = torch.arange(128)[None, :]
            first = (positions - 127).clamp(min=0)
            expected = (first + cols) % DEPTH + slot * DEPTH
            expected[first + cols > positions] = 2**32 - 1
            assert torch.equal(indices[: len(positions)], expected)
            padding = indices[len(positions) :]
            assert (padding[:, 0] == slot * DEPTH + lo % DEPTH).all()
            assert (padding[:, 1:] == 2**32 - 1).all()
        with safe_open(d / "layer_00.safetensors", framework="pt") as f:
            gold = f.get_tensor("attn_out").float()
            assert out.dtype == ttnn.bfloat16
            got = gather_rows(out).float()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            assert torch.equal(got, gather_rows(out).float())
            assert torch.isfinite(got).all()
            pcc = torch.corrcoef(torch.stack((got.flatten(), gold.flatten())))[0, 1]
            relative = (gold - got).norm() / gold.norm()
            print(f"Layer zero attention PCC {pcc.item()} relative L2 {relative.item()}")
            assert pcc >= 0.99 and relative <= 0.15


@pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [dict(l1_small_size=24576, trace_region_size=256 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)],
    indirect=True,
)
def test_sparse_owner_and_consumer(mesh_device, tmp_path):
    """Use the saved prefix only. Layer 3 must read the current layer 2 selection and pair history."""
    from models.demos.deepseek_v3_d_p.tests.flash41.records import RecordReader, decode_record
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.history import HistoryScratch, PairSource
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.serving import ServedCache
    from models.demos.deepseek_v3_d_p.utils.sub_device_trace import CapturedCall
    from tt_py_test_utils_common.flash_bfp4_reference import encode_rows

    if not os.environ.get("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Requires Flash checkpoint and final chunk at 51200")
    weights = FlashCheckpoint(Path(os.environ["DSV41_HF"]))
    weights.verify_revision()
    d = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    config = weights.text
    start, end = 51200, 56320
    assert d.name == "chunk_10"
    roles = weights.roles
    assert roles[3].topk_source == 2
    mesh = mesh_device
    served = ServedCache(mesh, 2, 27 * 5120)
    storage = served.bind(mesh)
    scratch = HistoryScratch(storage, dispatch_from=start)
    source = PairSource(mesh, weights, roles[2], config, served, scratch)
    angles = FlashAngles(mesh, end, theta=config["compress_rope_theta"], scaling=config["rope_scaling"])
    pos = torch.arange(start, end).reshape(1, -1)
    positions = ttnn.from_torch(pos, dtype=ttnn.uint32, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1))
    meta = ttnn.from_torch(
        torch.tensor([0, start, end]).reshape(1, 1, 1, 3),
        dtype=ttnn.uint32,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )

    def seed(destination, indices, prefix):
        host = torch.zeros(tuple(destination.shape), dtype=torch.bfloat16)
        host[0, 0, indices] = prefix.bfloat16()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(host, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), destination
        )

    cache = d.parent / "kv_cache"

    def seed_history(destination, prefix):
        # Split the natural prefix into 32-pair stripes, then concatenate each chip's stripes.
        width = destination.shape[-1]
        host = torch.zeros(32, 2, 1, source.history.stride, width, dtype=prefix.dtype)
        stripes = prefix.reshape(-1, 32, 32, width).transpose(0, 1).reshape(32, -1, width)
        host[:, 0, 0, : stripes.shape[1]] = stripes
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0)
        image = ttnn.from_torch(
            host.flatten(0, 1), dtype=destination.dtype, layout=destination.layout, mesh_mapper=mapper
        )
        ttnn.copy_host_to_device_tensor(image, destination)

    prefix = slice(0, start // 2)
    with safe_open(cache / "layer_2.safetensors", framework="pt") as f:
        # The saved prefix precedes the model's BFP4 round trip.
        packed_prefix = encode_rows(f.get_slice("compress_kv_cache_layer_2")[prefix].bfloat16())
        seed_history(source.history.kv, packed_prefix)
        # Materialize served E4M3 times its per-row FP32 scale, then round each face row to BFP8.
        keys = f.get_slice("index_k_cache_layer_2")[prefix].bfloat16().float()
        scale = keys.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
        decoded = (keys / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
        groups = decoded.unflatten(-1, (-1, 16))
        step = torch.exp2((groups.abs().amax(-1, keepdim=True).frexp().exponent - 7).float())
        rounded = ((groups / step).round().clamp(-127, 127) * step).flatten(-2)
        seed_history(source.history.keys, rounded)

    calls = []
    for layer in (2, 3):
        op = FlashAttention(mesh, weights, layer, storage, pairs=source, owner=layer == 2)
        with safe_open(cache / f"layer_{layer}_at_51200.safetensors", framework="pt") as f:
            seed(
                op.window.cache,
                torch.arange(start - 128, start) % DEPTH,
                f.get_tensor(f"window_kv_cache_layer_{layer}"),
            )
        with safe_open(d / f"layer_{layer:02}.safetensors", framework="pt") as f:
            x = ttnn.from_torch(
                f.get_tensor("attn_norm").reshape(1, 1, 5120, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
            )
            calls.append((op, x, f.get_tensor("attn_out").float()))
            if layer == 2:
                gold = f.get_tensor("topk").long().sort(dim=-1).values

    def forward():
        rope = angles(positions)
        return [op(x, rope, meta, angles=angles, positions=positions) for op, x, _ in calls]

    # Only preallocated outputs can outlive both capture regions.
    outputs = forward()

    def run():
        for src, dst in zip(forward(), outputs, strict=True):
            ttnn.copy(src, dst)

    def addresses():
        return tuple(
            t.buffer_address() for t in (source.selected, scratch.absolute, scratch.compact, scratch.rank_length)
        )

    persistent = addresses()
    for use_dispatch in (False, True):
        scratch.dispatching = use_dispatch
        run()
        assert declared_seq_shard_factor(source.history.scratch.kv_shard) == 32
        assert declared_seq_shard_factor(source.history.active_keys) == 32
    eager_dispatch = [gather_rows(y).float() for y in outputs]
    gather, dispatch = CapturedCall(mesh), CapturedCall(mesh)
    try:
        scratch.dispatching = False
        gather.capture(run)
        scratch.dispatching = True
        before = scratch.planner.builds, scratch.planner.dispatches["ALL"]
        dispatch.capture(run)
        assert scratch.planner.builds == before[0] + 1
        assert scratch.planner.dispatches["ALL"] == before[1] + 1
        gather.replay()
        # Undo chip-major stripes and compare the live chunk with the original
        # BF16 rows exported to the decoder after independent host BFP4 packing.
        gathered = ttnn.to_torch(ttnn.get_device_tensors(scratch.kv_gather)[0])
        natural = gathered.reshape(32, -1, 32, 320).transpose(0, 1).reshape(-1, 320)
        assert torch.equal(natural[prefix], packed_prefix)
        exported = b"".join(RecordReader(served, tmp_path).read(1, 2, 0, start, end))
        assert torch.equal(natural[start // 2 : end // 2], encode_rows(decode_record(exported, False).bfloat16()))
        selected = read_shards(source.selected).reshape(5120, 640)
        assert torch.equal(selected[:, :128], (pos.T - 127 + torch.arange(128)) % DEPTH)
        ids = selected[:, 128:].contiguous() - 2 * DEPTH
        stride = source.history.stride
        assert (ids >= 0).all() and (ids < 32 * stride).all()
        # Invert the chip-major gather before comparing absolute winners.
        local = ids % stride
        ids = (local // 32 * 32 + ids // stride) * 32 + local % 32
        assert (ids < ((pos.T + 1) // 2)).all()
        assert (ids.diff(dim=-1) > 0).all()
        ranks = torch.searchsorted(gold, ids).clamp_max(511)
        overlap = (gold.gather(1, ranks) == ids).float().mean()
        print(f"[SC1] layer 2 selected pair overlap {overlap.item()}", flush=True)
        # Gate the attention output. Two close candidates can exchange ranks at the cutoff.
        actual = [gather_rows(y).float() for y in outputs]
        assert all(torch.equal(a, b) for a, b in zip(actual, eager_dispatch, strict=True))
        for i, (got, (_, _, want)) in enumerate(zip(actual, calls, strict=True)):
            error = (got - want).norm() / want.norm()
            pcc = torch.corrcoef(torch.stack((got.flatten(), want.flatten())))[0, 1]
            print(f"[SC1] layer {i+2} sparse attention PCC {pcc.item()} relative L2 {error.item()}", flush=True)
            assert pcc >= 0.99 and error <= 0.15
        # Both traces stay live as in serving. Replay the earlier capture
        # after dispatch to catch any retained per-plan scratch allocations.
        for program in (dispatch, gather, dispatch):
            program.replay()
            assert addresses() == persistent
            if program is dispatch:
                assert torch.equal(read_shards(scratch.absolute).reshape(5120, 512), ids)
            else:
                assert torch.equal(read_shards(source.selected).reshape_as(selected), selected)
            for got, y in zip(actual, outputs, strict=True):
                assert torch.equal(got, gather_rows(y).float())
        counts = [shard.unique().numel() for shard in ids.reshape(32, -1)]
        print(f"[SC1] layer 2 start={start} distinct_rows={counts} landed_B={sum(counts) * 320}", flush=True)
    finally:
        dispatch.release()
        gather.release()


@pytest.fixture(params=["wq_b", "wo_a", "engram"])
def banked_inputs(device, request):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.projection import upload_banked_projection

    groups, k, n = {"wq_b": (1, 1280, 32768), "wo_a": (8, 4096, 1024), "engram": (1, 6144, 25600)}[request.param]
    dense = groups == 1
    rng = torch.Generator().manual_seed(41)
    w = torch.randint(-16, 16, (groups, n, k), dtype=torch.int8, generator=rng)
    weight = upload_banked_projection(device, w[0] if dense else w[None])
    dtype = ttnn.bfloat16 if dense else ttnn.bfloat8_b
    activation = ttnn.from_torch(
        torch.randn(1, groups, 160, k, generator=rng),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16 if request.param == "wq_b" else ttnn.bfloat8_b,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if dense else ttnn.L1_MEMORY_CONFIG,
    )

    def project():
        return ttnn.experimental.deepseek_prefill.banked_projection(activation, weight, dtype=dtype)

    return project, groups, k, n


def test_banked_projection_is_deterministic(device, banked_inputs):
    project, groups, _, _ = banked_inputs

    def step():
        result = project()
        # The grouped output is BFP8 in L1. BF16 preserves its values and DRAM leaves
        # L1 free for subsequent replays while the checker retains its ten copies.
        return result if groups == 1 else ttnn.typecast(result, ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    out = step()
    ttnn.copy(out, ttnn.empty_like(out))
    failure = check_determinism(device, step, lambda: TracedStep(device, step))
    assert failure is None, failure


def banked_resource_floors(tokens, groups, k, n, grid):
    query = groups == 1
    # 8 banks x 11 WQ-B lanes or 10 WO-A lanes. A BFP8 weight tile takes 1,088 bytes.
    # For WQ-B, each bank's sender reads the BF16 latent once and outputs BF16 to DRAM.
    # WO-A activations and output are interleaved in L1. Exclude NoC and pack latency.
    banks = 8
    lanes = 11 if query else 10
    active = min(banks * lanes, grid.x * grid.y)
    traffic = groups * k * n // 1024 * 1088
    if query:
        activation_bytes = tokens * k // 1024 * (1088 if k == 6144 else 2048)
        traffic += banks * activation_bytes + 2 * tokens * n
    # Blackhole HiFi2 peak 2,048 FLOPs per cycle per worker; nominal 1.35 GHz.
    return {"DRAM": traffic / 512, "matrix": 2 * tokens * groups * k * n / (active * 2048 * 1.35)}


@pytest.mark.requires_host_iommu
@skip_with_watcher("Watcher changes device timing")
@skip_with_llk_assert("LLK asserts change device timing")
def test_banked_projection_performance(device, banked_inputs):
    require_realtime_profiler("Flash banked projection")
    project, groups, k, n = banked_inputs

    def run():
        for _ in range(11):
            project()

    _, records = profile_realtime_program(device, run, collect_all=True)
    samples = [
        r["duration_ns"]
        for r in sorted(records, key=lambda r: r["runtime_id"])
        if any("banked_projection/device/kernels/compute.cpp" in src for src in r["kernel_sources"])
    ]
    assert len(samples) == 11, samples
    measured = median(samples[1:])
    bounds = banked_resource_floors(160, groups, k, n, device.compute_with_storage_grid_size())
    print(
        f"banked {groups}x{k}x{n}: {measured:.0f} ns, samples {samples[1:]}, floors ns {bounds}, "
        f"full-overlap limit {max(bounds, key=bounds.get)}, utilization { {k: round(v/measured, 3) for k,v in bounds.items()} }"
    )
    # BH Galaxy Rev B at 1.35 GHz, median of ten device launches after warmup.
    target_ns = {1280: 162_653, 4096: 102_011, 6144: 488_289}[k]
    assert 0.90 * target_ns <= measured <= 1.10 * target_ns, (measured, target_ns)
