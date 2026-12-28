# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 Flash parameters and lazy fixtures for shared prefill tests."""

import os
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    model_fabric_payload,
    stage_mesh_4x4,
    torus_x_device_params,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases import StageProfile
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig

NAME = "mistral_5_flash"
STAGE = StageProfile(
    NAME,
    (26, 26),
    slots=64,
    planes=3,
    relay=True,
    verify=True,
    payload=7232,
    small_l1=12288,
    capacity=2,
    gate="DEVICE_FP32",
    widths=(1, 4),
)
CONFIG = Path(__file__).resolve().parents[1] / NAME / "fixtures"

flash_stage_mesh = partial(
    stage_mesh_4x4,
    payload=model_fabric_payload(NAME),
    l1_small_size=FlashConfig.L1_SMALL_SIZE,
    name="4x4-line-ring",
)


def flash_block_cases(cfg, rank):
    """Use the recorded decoder schedule for full sweeps on each tray half."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    layout = FlashStage.build(cfg, rank, forward_chunks=1, users=FlashConfig.MAX_USERS).layout
    for i in layout.layers:
        yield ("dsa" if i in layout.dsa else "gdp"), i
        kind = cfg["ffn_layer_types"][i]
        if kind != "none":
            yield {"dense": "ffn", "moe": "moe"}[kind], i


def flash_checkpoint(kind, *layers):
    """One isolated block or all its instances, using the same line × ring fixture as the layer tests."""
    if os.getenv("M5_SWEEP_BLOCKS") == "1":
        from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config

        cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
        layers = [i for op, i in flash_block_cases(cfg, int(os.environ["M5_RANK"])) if op == kind]

    def decorate(fn):
        fn = pytest.mark.parametrize("layer", [pytest.param(i, id=f"{kind}{i}") for i in layers])(fn)
        fn = pytest.mark.uncollect_if(
            pred=lambda **_: not (os.getenv("M5_CHECKPOINT") and os.getenv("M5_BLOCK_INPUTS"))
        )(fn)
        return flash_stage_mesh(trace_region_size=128 << 20)(pytest.mark.timeout(1800)(fn))

    return decorate


def check_worker_l1(mesh):
    """Verify the effective per-core split once, outside the timed window."""
    main, small = (
        ttnn.get_memory_view(mesh, kind).total_bytes_per_bank for kind in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
    )
    print(f"Flash worker L1 main={main} small={small} total={main + small}", flush=True)
    assert small == FlashConfig.L1_SMALL_SIZE


def recorded_layer(mesh_device, layer):
    """Supply one recorded layer to the dense, recurrent and sparse attention benchmarks."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.golden import load_inputs
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.moe_reference import routed_cache
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.block import FlashLayer
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import LAYERS_PER_STAGE, FlashStage
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
    from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
    from tt_py_test_utils_common.realtime_profiler_utils import require_realtime_profiler

    require_high_power("Flash F1 block perf")
    require_realtime_profiler("Flash F1 block perf")
    root = Path(os.environ["M5_CHECKPOINT"])
    values, source = load_inputs(Path(os.environ["M5_BLOCK_INPUTS"]), root, layer)
    print(f"Flash F1 L{layer} recorded activations {source}")
    ref = NemoChonkReference(root, layers=[layer])
    block = None
    try:
        stage = FlashStage.build(ref.cfg, layer // LAYERS_PER_STAGE, forward_chunks=1, users=16)
        cache = routed_cache(mesh_device, ref.ckpt)
        block = FlashLayer(mesh_device, ref.cfg, stage, layer, ref.w[layer], cache_path=cache)
        yield block, values
    finally:
        if block and block.dsa:
            block.attention.release_sparse_mla_overlap_manager()
        release_blocks(mesh_device)
        ref.ckpt.close()


def check_stage(adapter, hf, params, expect_error):
    p = replace(params, use_trace=False)
    stage = adapter.stage_for(hf, p)
    assert adapter.stage_for(hf, params).token_slots() == stage.token_slots()
    for changes, reason in [
        (dict(sp_axis=1, tp_axis=0), "26-layer"),
        (dict(first_layer_idx=25), "boundary"),
        (dict(num_links=1), "two fabric links"),
        (dict(tp_shard_kv=False), "TP-sharded"),
        (dict(indexer_cache_dtype=ttnn.bfloat16), "BFP8_B"),
        (dict(mtp_levels=1), "text prefill"),
        (dict(max_seq_len=1048576), "padded"),
    ]:
        with expect_error(ValueError, reason):
            adapter.stage_for(hf, replace(p, **changes))

    if p.is_first_rank:
        with expect_error(ValueError, "Only the final"):
            adapter.stage_for(hf, replace(p, kv_only_last_layer=True))


def build_runtime(adapter, params, monkeypatch):
    """Exercise the real constructor and stage checks with synthetic layer weights."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import runtime
    from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

    hf = adapter.load_hf_config()
    model = SimpleNamespace(stage=adapter.stage_for(hf, params))

    def make_stage(mesh, weights, rank, *, users, forward_chunks, kv_only_last_layer, cache_path):
        assert weight_cache_dump_mode() == ttnn.DumpTensorMode.LOCAL
        assert weights is hf and rank == int(params.is_last_rank)
        assert (users, forward_chunks, kv_only_last_layer) == (
            params.num_users,
            params.forward_chunks,
            params.kv_only_last_layer,
        )
        return model

    monkeypatch.setattr(runtime, "FlashWeights", lambda path: hf)
    monkeypatch.setattr(runtime.FlashRuntime, "MODEL_CLS", staticmethod(make_stage))
    rt = adapter.build_runtime(mesh_device=object(), hf_config=hf, params=params)
    assert rt.config.moe_impl == "block"
    return rt


CACHE_ERROR = ValueError
MISSING_MARKER = "without a checkpoint identity"


def claim_cache(source, directory, arch):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import Checkpoint
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache

    (source / "params.json").write_bytes((CONFIG / "params.json").read_bytes())
    assert claim_routed_cache(directory, Checkpoint(source), arch) == directory


def forward_validators(adapter, width, users):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    cfg = vars(adapter.load_hf_config())
    return [FlashStage.build(cfg, rank, forward_chunks=width, users=users) for rank in range(2)]


def worker_state(monkeypatch):
    from models.demos.common.prefill.runners import migration
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KvLayout

    cfg = load_config(CONFIG)
    layout = KvLayout(cfg, range(26, 52), 1048576, 16)
    state = SimpleNamespace(
        kda_states=SimpleNamespace(geometry=layout.geo, num_slots=16, layer_ids=tuple(layout.gdp)),
        live_prefixes={15: 1},
    )
    table = SimpleNamespace(
        num_configs=lambda: 4,
        config_name=CONFIGS.__getitem__,
        config=lambda _: SimpleNamespace(num_slots=16),
    )
    monkeypatch.setattr(ttnn.experimental.disaggregation, "import_from_protobuf_file", lambda _: table)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(migration, "_build_device_map", lambda *_: [(1, i, 900 + i) for i in range(16)])
    return state, [bytearray(layout.record_bytes(i)) for i in range(4)]


OUTPUT_FIELDS = ("key", "value", "index_key", "gdp_state", "conv_state")


def worker_probe(monkeypatch, field):
    from models.demos.common.prefill.runners import prefill_producer

    state, pages = worker_state(monkeypatch)
    if field in ("value", "key"):
        pages[0][0 if field == "value" else 256] = 0x7F  # E4M3 NaN
    if field == "index_key":
        pages[1][0], pages[1][64] = 255, 127  # BFP8_B nonfinite
    if field == "gdp_state":
        pages[2][:4] = bytes.fromhex("0000c07f")
    if field == "conv_state":
        pages[3][:2] = bytes.fromhex("c07f")
    seen = []

    def read(table, ids, cid, layer, slot, positions):
        assert len(ids) == 16
        seen.append((cid, layer, slot, positions[0], len(positions)))
        return [pages[cid]] + [bytes(len(pages[cid]))] * (len(positions) - 1)

    monkeypatch.setattr(prefill_producer, "_read_chunks", read)

    def verify(out):
        assert seen == [(0, 48, 15, 0, 1), (1, 48, 15, 0, 1), (2, 51, 15, 0, 80), (3, 51, 15, 0, 440)]
        if field:
            assert f"Flash output {field} nonfinite_rows=1 " in out

    return state, 17, {15: 1}, verify


def _stage_table(mesh, stage, state, cfg, path=None):
    from models.demos.common.prefill.runners.migration import allgather_kv_stage_layouts
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import build_table, migration_stages
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import LAYERS_PER_STAGE

    layouts = allgather_kv_stage_layouts(mesh, migration_stages(stage, state), tuple(mesh.shape))
    if len(layouts[0]) == 1:
        # Standalone 4x4 runs need disjoint peer IDs to build a complete table. Only local pages are read.
        rank = stage.layout.layers[0] // LAYERS_PER_STAGE
        peer = 1 - rank
        peer_id = ttnn.MeshId(1 + int(layouts[0][0]["fnids"][0][0].mesh_id))
        for stages in layouts:
            (local,) = stages
            local["rank"] = rank
            nodes = [[ttnn.FabricNodeId(peer_id, int(fid.chip_id)) for fid in row] for row in local["fnids"]]
            stages.insert(peer, dict(local, rank=peer, first_layer=peer * local["count"], fnids=nodes))
    return build_table(cfg, layouts, state=state, users=stage.layout.slots, depth=stage.layout.max_seq, path=path)


def flash_stage_reader(mesh, stage, state, cfg, *, table=None):
    """Decode local live pages through the actual producer UMD path."""
    from models.demos.common.prefill.runners.migration import _build_device_map
    from models.demos.common.prefill.runners.prefill_producer import _read_chunks
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    if table is None:
        table = _stage_table(mesh, stage, state, cfg)
    ids = {(m, c): u for m, c, u in _build_device_map(mesh, tuple(mesh.shape))}

    def read(layer, slot, length, *, start=0):
        assert layer in stage.layout.layers
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return _read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length - start, stage.layout.geo, pages, start=start)

    return read


INDEXED = True
TABLE_LAYERS = STAGE.layers[0]
CACHE_PARAMS = pytest.param(
    (4, 4),
    torus_x_device_params(fabric_payload_size=STAGE.payload, l1_small_size=STAGE.small_l1),
    0,
    2560,
    NAME,
    id="torus-x-4x4-" + NAME,
    marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
)


def hybrid_cache(mesh, adapter, params):
    import torch

    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    cfg = load_config(CONFIG)
    rank = int(os.getenv("M5_RANK", "0"))
    start = sum(STAGE.layers[:rank])
    layout = KvLayout(cfg, range(start, start + STAGE.layers[rank]), params.max_seq_len, params.num_users)
    stage = FlashStage(layout, 1)
    state = stage.allocate_caches(mesh)

    def upload(x, slab):
        # Shard the fixture by chip before uploading the native slab.
        host = ttnn.from_torch(
            x.transpose(1, 2).flatten(0, 1).flatten(1, 2).contiguous(),
            layout=slab.layout,
            dtype=slab.dtype,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(0, 1)),
        )
        ttnn.copy_host_to_device_tensor(host, slab)

    def write_state(patterns):
        # Native convolution order groups Q, K0..K2 and V0..V2 across stored heads.
        order = [
            base + lane * width + j
            for lane in range(3)
            for base, width in ((0, 2), (6, 2), (12, 2), (18, 2), (24, 1), (27, 1), (30, 1))
            for j in range(width)
        ]
        slabs = state.kda_states
        recurrent = torch.zeros(4, 4, *slabs.recurrent.shape)
        recurrent[..., 64:] = float("nan")  # a wrong stride must never pass a migration check
        taps = torch.zeros(4, 4, *slabs.convolution.shape, dtype=torch.bfloat16)
        for (slot, layer), (carry, conv) in patterns.items():
            batch = slabs.batch_index(slot, layer)
            heads = recurrent[:, :, batch]
            history = torch.zeros(4, 4, 33, 192, dtype=torch.bfloat16)
            # Start with the checkpoint's Q, three K and three V projections.
            by_head = torch.cat([x.reshape(40, -1, 3) for x in conv.T.split((5120, 15360, 7680))], dim=1)
            for head in range(40):
                r, c, j = layout.head_owner(head)
                heads[r, c, j, :, :64] = carry[head]
                history[r, c, j * 11 : (j + 1) * 11] = by_head[head].reshape(11, 64, 3).transpose(1, 2).reshape(11, 192)
            taps[:, :, batch, order] = history
        upload(recurrent, slabs.recurrent)
        upload(taps, slabs.convolution)

    def publish(table_path):
        path = _stage_table(mesh, stage, state, cfg, str(table_path))
        return ttnn.experimental.disaggregation.import_from_protobuf_file(str(path))

    def verify_migration(table, patterns):
        read = flash_stage_reader(mesh, stage, state, cfg, table=table)
        for (slot, layer), (carry, conv) in patterns.items():
            live = read(layer, slot, params.chunk_size)
            torch.testing.assert_close(live["gdp_state"], carry.transpose(-1, -2), atol=0, rtol=0)
            torch.testing.assert_close(live["conv_state"], conv.T, atol=0, rtol=0)

    return SimpleNamespace(
        caches=state,
        layers=layout.layers,
        token_layers=[i for i in FlashConfig.DSA_LAYERS if i in layout.layers],
        write_state=write_state,
        publish=publish,
        verify_migration=verify_migration,
    )
