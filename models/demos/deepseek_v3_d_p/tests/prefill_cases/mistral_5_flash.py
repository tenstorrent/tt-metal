# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral 5 Flash parameters and lazy fixtures for shared prefill tests."""

import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, stage_mesh_4x4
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


def requires_checkpoint(*inputs):
    """Keep the same test IDs when local checkpoint or replay data is unavailable."""
    missing = [name for name in ("M5_CHECKPOINT", *inputs) if not os.getenv(name)]
    return pytest.mark.skipif(bool(missing), reason="requires " + ", ".join(missing))


def checkpoint(kind, *layers):
    """One isolated block or all its instances, using the same line × ring fixture as the layer tests."""
    inputs = ["M5_BLOCK_INPUTS"]
    if kind == "moe" and os.getenv("M5_MOE_EXTRA_REPLAYS"):
        inputs.append("M5_GOLDEN")
    sweep = os.getenv("M5_SWEEP_BLOCKS") == "1"
    if sweep:
        inputs.append("M5_RANK")
    if sweep and os.getenv("M5_RANK"):
        from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config

        cfg = load_config(Path(os.getenv("M5_CHECKPOINT") or CONFIG))
        layers = [i for op, i in flash_block_cases(cfg, int(os.environ["M5_RANK"])) if op == kind]

    def decorate(fn):
        from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case

        fn = pytest.mark.parametrize(
            "block_case,layer", [pytest.param(get_case(NAME), i, id=f"{kind}{i}") for i in layers]
        )(fn)
        fn = requires_checkpoint(*inputs)(fn)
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


RUNTIME_MOE_IMPL = "block"


def stage_slots(adapter, hf, params):
    return adapter.stage_for(hf, params).token_slots()


def invalid_stage_params(params):
    yield dict(sp_axis=1, tp_axis=0), "26-layer"
    yield dict(first_layer_idx=25), "boundary"
    yield dict(num_links=1), "two fabric links"
    yield dict(tp_shard_kv=False), "TP-sharded"
    yield dict(indexer_cache_dtype=ttnn.bfloat16), "BFP8_B"
    yield dict(mtp_levels=1), "text prefill"
    yield dict(max_seq_len=1048576), "padded"
    if params.is_first_rank:
        yield dict(kv_only_last_layer=True), "Only the final"


def build_runtime(adapter, params, monkeypatch):
    """Exercise the real constructor and stage checks with synthetic layer weights."""
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash import runtime
    from models.demos.deepseek_v3_d_p.utils.weight_cache_dump import weight_cache_dump_mode

    hf = adapter.load_hf_config()
    calls = []

    def make_stage(mesh, weights, rank, *, users, forward_chunks, kv_only_last_layer, cache_path):
        calls.append((weight_cache_dump_mode(), weights is hf, rank, users, forward_chunks, kv_only_last_layer))
        return SimpleNamespace(stage=adapter.stage_for(hf, params))

    monkeypatch.setattr(runtime, "FlashWeights", lambda path: hf)
    monkeypatch.setattr(runtime.FlashRuntime, "MODEL_CLS", staticmethod(make_stage))
    rt = adapter.build_runtime(mesh_device=object(), hf_config=hf, params=params)
    expected = (
        ttnn.DumpTensorMode.LOCAL,
        True,
        int(params.is_last_rank),
        params.num_users,
        params.forward_chunks,
        params.kv_only_last_layer,
    )
    return rt, calls, [expected]


CACHE_DIR = "mistral_5_flash/4x4_sp0"
CACHE_ERROR = ValueError
MISSING_MARKER = "without a checkpoint identity"


def claim_cache(source, directory, arch):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.weights import Checkpoint
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.weight_cache import claim_routed_cache

    (source / "params.json").write_bytes((CONFIG / "params.json").read_bytes())
    return claim_routed_cache(directory, Checkpoint(source), arch)


def forward_validators(adapter, width, users):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    cfg = vars(adapter.load_hf_config())
    return [FlashStage.build(cfg, rank, forward_chunks=width, users=users) for rank in range(2)]


def worker_state(monkeypatch, users):
    from models.demos.common.prefill.runners import migration
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import CONFIGS, KvLayout

    cfg = load_config(CONFIG)
    layout = KvLayout(cfg, range(26, 52), 1048576, users)
    state = SimpleNamespace(
        kda_states=SimpleNamespace(geometry=layout.geo, num_slots=users, layer_ids=tuple(layout.gdp)),
    )
    table = SimpleNamespace(
        num_configs=lambda: 4,
        config_name=CONFIGS.__getitem__,
        config=lambda _: SimpleNamespace(num_slots=users),
    )
    monkeypatch.setattr(ttnn.experimental.disaggregation, "import_from_protobuf_file", lambda _: table)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda _: None)
    monkeypatch.setattr(migration, "_build_device_map", lambda *_: [(1, i, 900 + i) for i in range(16)])
    return state, [bytearray(layout.record_bytes(i)) for i in range(4)]


OUTPUT_FIELDS = ("key", "value", "index_key", "gdp_state", "conv_state")


def worker_probe(monkeypatch, field, extents):
    from models.demos.common.prefill.runners import prefill_producer

    state, pages = worker_state(monkeypatch, STAGE.slots)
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
        seen.append((len(ids), cid, layer, slot, positions[0], len(positions)))
        page = pages[cid].copy()
        if cid == 0 and len(positions) == 1:
            page[704] = 0x7F  # Stale NaN just after the last live V row must not count.
        return [page] + [bytes(len(page))] * (len(positions) - 1)

    monkeypatch.setattr(prefill_producer, "_read_chunks", read)

    expected = []
    for slot, length in sorted(extents.items()):
        for start in range(0, length, 2560):
            expected.extend((16, cid, 48, slot, start, (min(length - start, 2560) + 31) // 32) for cid in (0, 1))
        expected.extend([(16, 2, 51, slot, 0, 80), (16, 3, 51, slot, 0, 440)])
    totals = {"gdp_state": 2560 * len(extents), "conv_state": 28160 * len(extents)}
    messages = [
        f"Flash output {k} nonfinite_rows={int(k == field)} rows={totals.get(k,sum(extents.values()))}\n"
        for k in OUTPUT_FIELDS
    ]
    return state, STAGE.slots + 1, seen, expected, messages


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


def flash_stage_reader(mesh, stage, state, cfg):
    """Decode local live pages through the actual producer UMD path."""
    from models.demos.common.prefill.runners.migration import _build_device_map
    from models.demos.common.prefill.runners.prefill_producer import _read_chunks
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.validation import decode_layer

    table = _stage_table(mesh, stage, state, cfg)
    ids = {(m, c): u for m, c, u in _build_device_map(mesh, tuple(mesh.shape))}

    def read(layer, slot, length, *, start=0):
        ttnn.synchronize_device(mesh)

        def pages(cid, positions):
            return _read_chunks(table, ids, cid, layer, slot, positions)

        return decode_layer(layer, length - start, stage.layout.geo, pages, start=start)

    return read


KV_RECORD_BYTES = 32 * 704
STATE_WINDOW = 28_160
INDEXED = True
TABLE_LAYERS = STAGE.layers[0]
CACHE_PARAMS = [STAGE.device_case(0, 2560, NAME, sum(STAGE.layers[:rank]), id=f"hybrid-stage{rank}") for rank in (0, 1)]


def table_cases(model):
    for width in STAGE.widths:
        yield pytest.param(model, dict(users=2, depth=2592, width=width), id=f"{model}-f{width}")
        if os.getenv("M5_FULL_TABLE") == "1":
            full = dict(users=STAGE.slots, depth=1048576, width=width)
            yield pytest.param(model, full, marks=pytest.mark.timeout(1200), id=f"{model}-full-f{width}")


def published_table(tmp_path, monkeypatch, model, **profile):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.test_migration import host_table

    monkeypatch.setenv("PREFILL_HF_MODEL", str(CONFIG))
    table, layout, _, _ = host_table(tmp_path, load_config(CONFIG), **profile)
    return table, layout.dsa, layout.gdp


def stage_cache_layout(adapter, hf, p, state):
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.migration import migration_stages

    stage = adapter.stage_for(hf, p)
    slots = p.num_users + (p.forward_chunks == 4)
    slabs = migration_stages(stage, state)
    estimate = sum(stage.layout.slab_bank_bytes(i, s.count, token_slots=slots) for i, s in enumerate(slabs))
    layers = 20 * p.num_users
    specs = [
        (state.kda_states.recurrent, (layers, 3, 128, 64), ttnn.float32, 4096),
        (state.kda_states.convolution, (layers, 33, 192), ttnn.bfloat16, 384),
    ]
    return 6 * slots, 6 * slots, estimate, specs, slabs, [6, 6, 20, 20]


def hybrid_cache(mesh, adapter, params):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.config import load_config
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.kv_layout import KvLayout
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import FlashStage

    cfg = load_config(CONFIG)
    start = params.first_layer_idx
    layout = KvLayout(cfg, range(start, start + params.num_layers), params.max_seq_len, params.num_users)
    stage = FlashStage(layout, 1)
    state = stage.allocate_caches(mesh)

    def upload(slab, pages):
        rows = pages.reshape(4, 4, *slab.shape).transpose(1, 2).flatten(0, 1).flatten(1, 2)
        mapper = ttnn.ShardTensor2dMesh(mesh, mesh_shape=tuple(mesh.shape), dims=(0, 1))
        host = ttnn.from_torch(rows.contiguous(), layout=slab.layout, dtype=slab.dtype, mesh_mapper=mapper)
        ttnn.copy_host_to_device_tensor(host, slab)

    def write_state(patterns):
        # Seed native pages from the independent address map, without asking the table where to write.
        from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.test_migration import address_pattern

        slabs = state.kda_states
        rec = torch.zeros(16, *slabs.recurrent.shape)
        taps = torch.zeros(16, *slabs.convolution.shape, dtype=torch.bfloat16)
        chip, band = torch.tensor(list(address_pattern(layout, 2))).T
        owner, page = torch.tensor(list(address_pattern(layout, 3))).T
        for (slot, layer), (carry, conv) in patterns.items():
            batch = slabs.batch_index(slot, layer)
            # Two contiguous V bands per carry. Convolution is Q, three K and three V projections.
            rec[chip[::2], batch, band[::2] // 2] = carry
            heads = torch.cat([x.reshape(40, -1, 3) for x in conv.T.split((5120, 15360, 7680))], dim=1)
            taps[owner, batch, page] = heads.reshape(-1, 64, 3).transpose(1, 2).reshape(-1, 192)
        upload(slabs.recurrent, rec)
        upload(slabs.convolution, taps)

    def publish(table_path):
        path = _stage_table(mesh, stage, state, cfg, str(table_path))
        return ttnn.experimental.disaggregation.import_from_protobuf_file(str(path))

    return SimpleNamespace(
        caches=state,
        layers=layout.layers,
        token_layers=[i for i in FlashConfig.DSA_LAYERS if i in layout.layers],
        write_state=write_state,
        publish=publish,
    )


def serving_moe():
    if os.getenv("PREFILL_MODEL") != NAME or os.getenv("TT_RUN_RANK") not in {"0", "1"}:
        return pytest.mark.skip(reason=f"requires the two-rank {NAME} launcher")
    return requires_checkpoint("M5_BLOCK_INPUTS", "M5_GOLDEN", "M5_MOE_EXTRA_REPLAYS", "PREFILL_TTNN_CACHE")


def moe_replay():
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash import moe_reference

    return moe_reference


def gather_case(mesh, tmp_path, monkeypatch):
    return moe_replay().gather_weights(mesh, tmp_path, monkeypatch), dict(
        total=512, chunk=2560, activation=4, split_down_k=True
    )


def check_moe_plan(ffn, block, width):
    assert block.resources.config.forward_chunks == width
    assert block.splits == 1 and block.head_fit.planned[0].layout.row_chunks >= 1
    layout = ffn._routed_layout(block)
    moe_replay().check_routed_traffic(layout)
    assert layout["down_k_tiles"] == 28 and layout["down_columns_per_core"] == [8] * 48
    assert sorted(zip(layout["down_k_first"], layout["down_first_columns"], strict=True)) == [
        (k, c) for k in range(0, 224, 28) for c in range(0, 48, 8)
    ]
    writers = [c for k, c in zip(layout["down_k_first"], layout["down_out_first"], strict=True) if k < 112]
    assert sorted(writers) == list(range(0, 48, 2))


def moe_weights(chips):
    """Use the stage's BFP4_B storage reference and one chip's pool of two-matrix experts."""
    from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bf16_gate, _bfp4_round_trip
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import create_latent_weights

    cfg = FlashConfig
    h, latent, intermediate = cfg.EMB_SIZE, cfg.ROUTED_EXPERT_HIDDEN_SIZE, cfg.MOE_INTERMEDIATE_SIZE
    g = torch.Generator().manual_seed(27)

    def expert(width):
        return {
            "up_proj": (torch.randn(intermediate, width, generator=g) * width**-0.5).bfloat16(),
            "down_proj": (torch.randn(width, intermediate, generator=g) * intermediate**-0.5).bfloat16(),
        }

    count = cfg.NUM_ROUTED_EXPERTS
    pool = [{name: _bfp4_round_trip(w) for name, w in expert(latent).items()} for _ in range(count // chips)]
    return {
        "gate_weights": _bf16_gate(count, h, g),
        "routed_expert_weights": [pool[e % len(pool)] for e in range(count)],
        "shared_expert_weights": expert(h),
        "latent_weights": create_latent_weights(h, latent, seed=3456),
    }


def moe_shared_input(x):
    """Different from the shortcut on every row, independent of the padding mask."""
    return x.flip(-1)


def moe_reference(x, sd):
    """Flash FP32 MoE with biased selection, unbiased combine and a separate shared input."""
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import clamped_relu2, rms_norm

    cfg = FlashConfig
    gate, latent = sd["gate_weights"], sd["latent_weights"]
    x = x.float()
    logits = x @ gate["weight"].float().T
    ids = (logits + gate["e_score_correction_bias"]).topk(cfg.NUM_EXPERTS_PER_TOKEN).indices
    weights = logits.gather(1, ids).sigmoid()
    weights = weights / weights.sum(-1, keepdim=True) * cfg.ROUTE_SCALE

    def expert(p, rows):
        up = rows @ p["up_proj"].float().T
        return clamped_relu2(up, cfg.ACTIVATION_TANH_CLAMP_SCALE) @ p["down_proj"].float().T

    z = x @ latent["down_proj"].float().T
    acc = torch.zeros_like(z)
    for e in torch.unique(ids).tolist():
        tok, k = (ids == e).nonzero(as_tuple=True)
        values = expert(sd["routed_expert_weights"][e], z[tok])
        acc.index_add_(0, tok, values * weights[tok, k, None])
    routed = rms_norm(acc, latent["norm"], 1e-5, torch.float32) @ latent["up_proj"].float().T
    return routed + expert(sd["shared_expert_weights"], moe_shared_input(x))


FFN_US = 800
KDA_US = {0: 1320, 1600: 1360}
RELAY_CORES = 6


def ffn_activation(x, clamp):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import clamped_relu2

    return clamped_relu2(x, clamp)


def relay_case(mesh, request):
    from models.demos.deepseek_v3_d_p.reference.mistral_5_flash.model import NemoChonkReference
    from models.demos.deepseek_v3_d_p.tt.kda.multi_update import TtMultiUpdateKDA
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, FlashStage

    ref = NemoChonkReference(os.environ["M5_CHECKPOINT"], layers=(0,))
    request.addfinalizer(ref.ckpt.close)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=2)
    state = stage.allocate_caches(mesh)
    block = TtMultiUpdateKDA(
        mesh,
        ref.w[0],
        stage.layout.geo,
        chunk_size=stage.layout.chunk,
        max_seq_len=stage.layout.max_seq,
        eps=ref.eps,
        decay_lower_bound=ref.cfg["linear_decay_lower_bound"],
    )
    chunks = (
        (0, 0, 1600),
        (1, 0, CHUNK),
        (0, 1600, CHUNK),
        (1, CHUNK, 1),
        (0, 4160, 2),
        (1, 0, CHUNK),
        (0, 0, CHUNK),
        (1, CHUNK, CHUNK),
        (1, 2 * CHUNK, 672),
        (1, 5792, CHUNK),
        (1, 8352, 1),
        (1, 0, 2),
    )
    return ref, block, state, flash_stage_reader(mesh, stage, state, ref.cfg), CHUNK, chunks


def check_idle_heads(slabs, ends):
    from models.demos.deepseek_v3_d_p.tests.kda.utils import _device_shards

    # The last two SP owners in each column each have one unused lane.
    carry = torch.stack(_device_shards(slabs.recurrent))
    for slot in ends:
        entry = carry[:, slabs.batch_index(slot, 0)]
        assert not entry.reshape(4, 4, 3, 128, 64)[2:, :, 2].count_nonzero()


DSA_BOX = "Galaxy 4x4"
REAL_DATA_LAYERS = {"L23-median": 23, "L32-max": 32}
DSA_US = {0: 1300, 51200: 1950, 512000: 4950, 1_044_480: 7200}


def dsa_module():
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash import dsa_data

    return dsa_data


def dsa_input(layer):
    return dsa_module().FlashInputs(os.environ["M5_DSA_TRACE"], layer)


def rotated_cases():
    def inputs(*args, migration):
        return dsa_module().rotated_chunks(*args, migration=migration)

    for suffix, migration in (("", False), ("-migration", True)):
        yield pytest.param(
            NAME,
            (4, 4),
            2560,
            STAGE.device_params(),
            [672, 2560, 641],
            partial(inputs, migration=migration),
            marks=(pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), requires_checkpoint()),
            id=f"{NAME}-4x4{suffix}",
        )


def real_data_params(box, depths):
    params = box.device_params(
        fabric_payload_size=STAGE.payload, l1_small_size=STAGE.small_l1, trace_region_size=32 << 20
    )
    marks = requires_checkpoint("M5_DSA_TRACE")
    return [
        pytest.param(box.mesh, params, NAME, NAME, layer, depths, id=f"{box.id}-{NAME}-{layer}", marks=marks)
        for layer in REAL_DATA_LAYERS
    ]


def crossover_cases():
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case

    def probe(i, depths, kind, synthetic=False):
        return pytest.param(
            get_case(NAME),
            i,
            depths,
            synthetic,
            id=f"stage{i // STAGE.layers[0]}-layer{i}-{kind}",
            marks=requires_checkpoint() if synthetic else requires_checkpoint("M5_DSA_TRACE"),
        )

    seam = [FlashConfig.TWO_LEVEL_FROM + j * 2560 for j in (-2, -1, 0)]
    for i in FlashConfig.DSA_LAYERS:
        yield probe(i, seam, "switch")
    for i in REAL_DATA_LAYERS.values():
        yield probe(i, [512000], "long-code-debug-512k")
        yield probe(i, [512000, max(DSA_US)], "long-synthetic-512k-1m")


def layer_sample():
    rank = int(os.getenv("M5_RANK", "0"))
    return (0, 2, 3, 4) if rank == 0 else (50, 26, 27, 28)


def reference_cases():
    marks = (requires_checkpoint("M5_GOLDEN"),)
    rank = int(os.getenv("M5_RANK", "0"))
    start = sum(STAGE.layers[:rank])
    for i in range(start, start + STAGE.layers[rank]):
        label = "family" if i in layer_sample() else "layer"
        yield STAGE.device_case(replay_reference, i, id=f"{label}{i:02d}", marks=marks)

    for i in layer_sample():
        yield STAGE.device_case(replay_reference, ("packed", i), id=f"packed-F4-L{i:02d}", marks=marks)

    yield STAGE.device_case(replay_reference, "warmup", id="mixed-width", marks=(*marks, pytest.mark.timeout(600)))
    slow = (*marks, pytest.mark.timeout(5400))
    yield STAGE.device_case(replay_reference, "resident", id="resident", marks=slow)
    for width in STAGE.widths:
        yield STAGE.device_case(
            replay_reference, ("prefix", width), id=f"prefix-F{width}", trace_region_size=256 << 20, marks=slow
        )


def replay_reference(mesh, device, request, layer, compare):
    from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layers import resident_replay as replay

    if isinstance(layer, int):
        replay.isolated_layer(mesh, layer, compare)
    elif isinstance(layer, tuple) and layer[0] == "packed":
        replay.packed_layer(mesh, layer[1], compare)
    elif layer == "warmup":
        replay.mixed_width_warmup(mesh, compare)
    elif layer == "resident":
        replay.resident_stage(mesh, compare)
    else:
        replay.isolated_prefix(mesh, request.getfixturevalue("monkeypatch"), layer[1], compare)


def trace_cases():
    def stage(mesh, request, scenario):
        from models.demos.deepseek_v3_d_p.tests.mistral_5_flash.layers.trace_replay import trace_stage

        return trace_stage(mesh, request, scenario=scenario)

    for scenario, timeout, inputs in (
        (1, 1800, ()),
        (4, 1800, ()),
        ("F1-dispatch", 3600, ()),
        ("F1-interleaved", 1800, ()),
        ("F4-tail", 2700, ("M5_REAL_REPLAY",)),
    ):
        label = f"F{scenario}" if isinstance(scenario, int) else scenario
        marks = (pytest.mark.timeout(timeout), requires_checkpoint(*inputs))
        yield STAGE.device_case([partial(stage, scenario=scenario)], id=label, marks=marks, trace_region_size=256 << 20)


def completion_runtime():
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.runtime import FlashRuntime

    return FlashRuntime


def completion_layer(rt, state, log):
    from models.demos.common.prefill.adapter import get_adapter
    from models.demos.common.prefill.prefill_chunk import PrefillChunk

    adapter = get_adapter(NAME)
    stage = adapter.stage_for(adapter.load_hf_config(), STAGE.params(0, rt.config.forward_chunks, num_users=16))
    rt._bind_cache(state)

    def forward(x, cache, *, chunks, prefix_lengths, on_write, device_chunks, moe_metadata, **kwargs):
        updates = stage.validate_forward(chunks, prefix_lengths=prefix_lengths)
        log.metadata = (device_chunks, moe_metadata)
        log.chunks = chunks
        for lane, c in enumerate(chunks):
            if not c.is_empty:
                log.events.append(("write", lane))
                if on_write:
                    on_write(3, lane, c)
        return x, updates

    # F1 may register the socket before compile. The masked warm-up must still emit no records.
    log.register_early = rt.config.forward_chunks == 1
    log.placeholder = PrefillChunk(0, 0, rt.config.chunk_size - 1)
    return SimpleNamespace(stage=stage, forward=forward)


def packing_case():
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.moe import moe_forward_kwargs

    return moe_forward_kwargs, "MoE metadata"
