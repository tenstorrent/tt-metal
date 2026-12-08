# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Capacity probe (tt/runners/reload_capacity.py): does a 36-layer Mistral Large 4 rank fit one 4x4 tray half?

Host tests: the byte arithmetic and the layer-kind map. The device probe allocates, on a 4x4 tray half, the rank's
weights as stand-ins of the cached per-chip shapes (written beforehand by the host step,
``python -m models.demos.deepseek_v3_d_p.tt.runners.reload_capacity``, to ``$ML4_CAPACITY_SPECS``), the MoE block's
non-routed weights the cache does not hold, the rank's KV caches through GLM-5.3's DSA cache constructor (the one
the shared MLA adapter serves Mistral Large 4 with), and the largest layer-independent forward buffers, and logs the
DRAM view after each step. An out-of-memory error is the answer "does not fit"; otherwise the log gives the room
left. That probe opens the mesh without a trace region (4074 MiB a bank; the runner's 256 MiB trace region leaves
4042) and charges one chunk a forward (a packed forward's dispatch, routed-output and score buffers grow with its
chunk count).

The forward probe (test_ml4_moe_forward_on_resident_rank) measures what those stand-ins leave out: on the mesh as the
runner opens it (trace region included), rank 0 resident with two of its MoE layers built by the ML4 runtime from
the real cache and run, at the end of an 8K and a 1M window. A filler squeezes the free DRAM down until the forward
fails, which brackets the forward's temporaries; the traced case captures the trace as the runner does.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from loguru import logger

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.runners import reload_capacity as C


def test_shard_bytes_by_hand():
    # bf8: 1088 B a tile; bf4: 576 B a tile; bf16 TILE pads to whole tiles; ROW_MAJOR is the plain volume
    assert C.shard_bytes((64, 64), "DataType.BFLOAT8_B", "Layout.TILE") == 4 * 1088
    assert C.shard_bytes((1, 1, 6144, 6144), "DataType.BFLOAT4_B", "Layout.TILE") == 192 * 192 * 576
    assert C.shard_bytes((1, 1, 16, 32), "DataType.BFLOAT16", "Layout.TILE") == 1 * 2048
    assert C.shard_bytes((1, 1, 16, 32), "DataType.BFLOAT16", "Layout.ROW_MAJOR") == 16 * 32 * 2
    assert C.shard_bytes((3, 100), "DataType.UINT32", "Layout.ROW_MAJOR") == 1200


def test_ml4_layer_kinds_cover_the_model_from_the_cached_layers():
    cfg = mistral_large_4_hf_config()
    kinds = {C.layer_kind(cfg, l) for l in range(cfg.num_hidden_layers)}
    cached = {C.layer_kind(cfg, l): l for l in (0, 1, 3, 17, 35, 39)}
    # every layer is a cached kind or charged as a larger cached one (own indexer and KV branch)
    for kind in kinds - set(cached):
        assert C._upper_kind(kind, cached) in cached
    assert C.layer_kind(cfg, 0) == ("dense", "indexer", "kv", False)
    assert C.layer_kind(cfg, 39) == ("moe", "indexer", "no_kv", True)
    assert C.layer_kind(cfg, 3)[3] and not C.layer_kind(cfg, 1)[3]


# ----------------------------------------------------------------------------------------------------------------
# Device probe
# ----------------------------------------------------------------------------------------------------------------

CHUNK = 2560
SP, TP = 4, 4
ROWS_PER_CHIP = CHUNK // SP // TP  # query rows a chip scores in the indexer


def _forward_buffers(max_seq_len: int) -> dict:
    """Per-chip shapes of the largest layer-independent forward buffers of a 4x4 DSA + MoE stage at 2560-token
    chunks, from GLM-5.3's 4x4 accounting (q171.3.7 obs. 2, 4; same hidden size 6144): the MoE dispatch buffer
    (20,960 bf16 tokens), the routed-expert output (same rows, bf8), the DSA indexer score buffer (160 query rows x
    the window, bf16) and the SP-sharded RoPE tables."""
    import ttnn

    return {
        "moe_dispatch": ((1, 1, 20960, 6144), ttnn.bfloat16),
        "routed_out": ((1, 1, 20960, 6144), ttnn.bfloat8_b),
        "indexer_scores": ((1, 1, ROWS_PER_CHIP, max_seq_len), ttnn.bfloat16),
        "rope_cos_sin": ((2, 1, max_seq_len // SP, 64), ttnn.bfloat16),
    }


def _alloc(mesh, shape, dtype, layout=None):
    import ttnn

    return ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), dtype, layout or ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )


def _dtype(name):
    import ttnn

    return {
        "DataType.BFLOAT16": ttnn.bfloat16,
        "DataType.BFLOAT8_B": ttnn.bfloat8_b,
        "DataType.BFLOAT4_B": ttnn.bfloat4_b,
        "DataType.FLOAT32": ttnn.float32,
        "DataType.UINT32": ttnn.uint32,
    }[name]


def _layout(name):
    import ttnn

    return ttnn.TILE_LAYOUT if "TILE" in name else ttnn.ROW_MAJOR_LAYOUT


def _rank_weight_stand_ins(mesh, specs: dict, cfg, layers, with_globals: bool) -> list:
    """Stand-ins of the cached per-chip weights of ``layers`` (each layer as its cached kind, or a larger cached
    kind), plus per MoE layer the MoE block's head weights the cache does not hold (read from the checkpoint at
    start-up): router [6144, 128] bf16 replicated and the shared expert (gate, up, down; I = 6144) in bf8, charged
    TP-sharded (an upper bound). ``with_globals``: the embedding too (a first rank)."""
    import ttnn

    kinds = {tuple(json.loads(k)): v for k, v in specs.items() if k.startswith("[")}
    held = []
    if with_globals:
        for s in specs["globals"]:
            held.append(_alloc(mesh, s.shape, _dtype(s.dtype), _layout(s.layout)))
    for layer in layers:
        kind = C.layer_kind(cfg, layer)
        src = kind if kind in kinds else C._upper_kind(kind, kinds)
        for s in kinds[src]:
            held.append(_alloc(mesh, s.shape, _dtype(s.dtype), _layout(s.layout)))
        if kind[0] == "moe":
            held.append(_alloc(mesh, (6144, 128), ttnn.bfloat16))
            for shape in ((6144, 6144 // TP), (6144, 6144 // TP), (6144 // TP, 6144)):
                held.append(_alloc(mesh, shape, ttnn.bfloat8_b))
    return held


def _rank_params(first: int, num_layers: int, max_seq_len: int, users: int, chunk: int = CHUNK, **overrides):
    """A stage of the ML4 4x4 manifest (tt/runners/manifests/mistral_large_4_4x4.json: SP 4 on axis 0, TP 4,
    2560-token chunks, scaled-FP8 TP-deduplicated KV, trace) with the runner's defaults (capacity factor 8, two
    links on Blackhole, the device gate)."""
    from dataclasses import replace

    from models.demos.common.prefill.adapter import PrefillRunParams

    params = PrefillRunParams(
        mesh_shape=(SP, TP),
        num_layers=num_layers,
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=False,
        max_seq_len=max_seq_len,
        chunk_size=chunk,
        num_users=users,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=None,
        tp_shard_kv=True,
        use_trace=True,
    )
    return replace(params, **overrides)


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((4, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.parametrize("users", [1, 4], ids=["1user", "4users"])
@pytest.mark.parametrize("max_seq_len", [8192, 1064960], ids=["8k", "1m"])
@pytest.mark.parametrize("rank", [0, 1], ids=["rank0", "rank1"])
@pytest.mark.timeout(1200)
def test_ml4_36_layer_rank_allocation(mesh_device, rank, max_seq_len, users):
    from models.common.utility_functions import is_blackhole
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter
    from models.demos.deepseek_v3_d_p.tt.runners.reload_pipeline import dram_view

    if not is_blackhole():
        pytest.skip("Blackhole 4x4 tray half")
    specs_path = os.environ.get("ML4_CAPACITY_SPECS")
    if not specs_path:
        pytest.skip("set ML4_CAPACITY_SPECS to the host step's specs json")
    specs = C.read_specs(Path(specs_path))
    cfg = mistral_large_4_hf_config(max_seq=max_seq_len)
    first = 36 * rank
    layers = range(first, first + 36)
    out = {"rank": rank, "layers": [first, first + 36], "max_seq_len": max_seq_len, "users": users, "steps": []}

    def step(what):
        v = dram_view(mesh_device)
        out["steps"].append({"what": what, **v})
        logger.info(
            f"[capacity] {what}: allocated {v['allocated_per_bank'] / 2**20:.0f} MiB/bank, free "
            f"{v['free_per_bank'] / 2**20:.0f} MiB/bank, largest free {v['largest_free_per_bank'] / 2**20:.0f} MiB/bank "
            f"({v['num_banks']} banks of {v['total_per_bank'] / 2**20:.0f} MiB)"
        )

    step("empty mesh")
    held = _rank_weight_stand_ins(mesh_device, specs, cfg, layers, with_globals=rank == 0)
    step("weights")
    caches = GLM53Adapter().allocate_kv_cache(
        mesh_device=mesh_device, hf_config=cfg, params=_rank_params(first, 36, max_seq_len, users)
    )
    step("kv caches")
    for name, (shape, dtype) in _forward_buffers(max_seq_len).items():
        held.append(_alloc(mesh_device, shape, dtype))
        step(f"+ {name}")
    log_dir = os.environ.get("ML4_CAPACITY_OUT")
    if log_dir:
        p = Path(log_dir) / f"capacity-rank{rank}-{max_seq_len}-{users}u.json"
        p.write_text(json.dumps(out, indent=1))
    del held, caches


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((4, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.timeout(1200)
def test_cached_layer_footprint_equals_stand_ins(mesh_device, layer):
    """The probe's stand-ins occupy what the real tensors do: a cached layer's tensorbins loaded onto the mesh take
    the same DRAM per bank as allocate_tensor_on_device of their per-chip specs."""
    import ttnn
    from models.common.utility_functions import is_blackhole
    from models.demos.deepseek_v3_d_p.tt.runners.reload_pipeline import dram_view

    if not is_blackhole():
        pytest.skip("Blackhole 4x4 tray half")
    cache = os.environ.get("ML4_CAPACITY_CACHE")
    if not cache:
        pytest.skip("set ML4_CAPACITY_CACHE to the Mistral Large 4 4x4 weight cache")
    specs = C.layer_specs(Path(cache), layer)
    base = dram_view(mesh_device)["allocated_per_bank"]
    real = [ttnn.load_tensor(p, device=mesh_device) for p in sorted(Path(cache).glob(f"layer_{layer}.*.tensorbin"))]
    real_bytes = dram_view(mesh_device)["allocated_per_bank"] - base
    del real
    base = dram_view(mesh_device)["allocated_per_bank"]
    stand = [_alloc(mesh_device, s.shape, _dtype(s.dtype), _layout(s.layout)) for s in specs]
    stand_bytes = dram_view(mesh_device)["allocated_per_bank"] - base
    del stand
    logger.info(
        f"[capacity] layer {layer}: real {real_bytes} B/bank, stand-ins {stand_bytes} B/bank, host count "
        f"{C.total_bytes(specs)} B/chip ({C.total_bytes(specs) / 8:.0f} B/bank over 8 banks)"
    )
    assert real_bytes == stand_bytes


# ----------------------------------------------------------------------------------------------------------------
# Device probe, forward temporaries: real MoE layers run on top of the rest of the resident rank
# ----------------------------------------------------------------------------------------------------------------

TRACE_REGION = 256 * 2**20  # the runner's default (PREFILL_TRACE_REGION_SIZE)
# DRAM a bank left free (largest block) for a forward, descending
SQUEEZE_MIB = (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
_FILLER_ROW = 16384  # bf16 ROW_MAJOR: one 32 KiB page a row, pages dealt round-robin over a chip's 8 DRAM banks


def _ml4_device_params(**overrides) -> dict:
    """The ML4 4x4 stage's mesh as the start-up test opens it (fabric payload, L1_SMALL) with the runner's trace
    region."""
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
    from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD

    return torus_x_device_params(
        fabric_payload_size=_ML4_FABRIC_PAYLOAD,
        l1_small_size=MistralLarge4Config.L1_SMALL_SIZE,
        trace_region_size=TRACE_REGION,
        **overrides,
    )


def _mem_view(mesh, buffer_type) -> dict:
    import ttnn

    v = ttnn.get_memory_view(mesh, buffer_type)
    return {
        "total_per_bank": v.total_bytes_per_bank,
        "allocated_per_bank": v.total_bytes_allocated_per_bank,
        "largest_free_per_bank": v.largest_contiguous_bytes_free_per_bank,
    }


def _filler(mesh, per_bank_bytes: int):
    """A DRAM tensor taking ``per_bank_bytes`` (rounded down to whole pages) of every bank of every chip."""
    import ttnn

    pages = per_bank_bytes // (2 * _FILLER_ROW) * 8
    if pages <= 0:
        return None
    return _alloc(mesh, (1, 1, pages, _FILLER_ROW), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)


def _linked_layers(cache: Path, layers, into: Path) -> Path:
    """A cache directory of symlinks to ``layers``' files of the real cache: the runtime reads through them, and
    anything start-up writes lands here, never in the shared cache."""
    into.mkdir()
    for layer in layers:
        for f in Path(cache).glob(f"layer_{layer}.*.tensorbin"):
            (into / f.name).symlink_to(f)
    return into


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (4, 4),
            _ml4_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="4x4",
        )
    ],
    indirect=True,
)
# 8K: 2048-token chunks (the KV window must be a multiple of 4096 and of the chunk); 1M: the manifest's 2560
@pytest.mark.parametrize("max_seq_len, chunk", [(8192, 2048), (1064960, CHUNK)], ids=["8k", "1m"])
@pytest.mark.parametrize("mode", ["eager", "traced"])
# cached MoE layers (I = 6144) with their own indexer and KV, built and run by the ML4 runtime; one layer against two
# tells what a layer adds from what the runtime adds once
@pytest.mark.parametrize("probe_layers", [(1, 2), (1,)], ids=["layers1-2", "layer1"])
@pytest.mark.timeout(1800)
def test_ml4_moe_forward_on_resident_rank(
    monkeypatch, tmp_path, mesh_device, device_params, max_seq_len, chunk, mode, probe_layers
):
    """Rank 0 resident (layers 0-35 and the embedding): layers 1 and 2 built by the ML4 runtime from the real cache
    (MoE block at I = 6144, the router and shared expert from the checkpoint), the other 34 layers as stand-ins, the
    KV caches of all 36, then a forward of one chunk at the end of the window (the largest indexer
    window). The KV caches are the model's own (MistralLarge4Adapter.allocate_kv_cache). Logs the DRAM per bank at
    each step and the L1 / L1_SMALL state.

    eager: the forward's temporaries are bracketed by squeezing: a filler leaves only N MiB a bank free (largest
    block) and the forward runs again, for N descending, until one fails. traced: compile and capture the trace as
    the runner does (static shapes: the capture's buffers are the forward's) and report the trace size."""
    import torch

    import ttnn
    from models.common.utility_functions import is_blackhole
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

    if not is_blackhole():
        pytest.skip("Blackhole 4x4 tray half")
    specs_path, cache = os.environ.get("ML4_CAPACITY_SPECS"), os.environ.get("ML4_CAPACITY_CACHE")
    if not specs_path or not cache:
        pytest.skip("set ML4_CAPACITY_SPECS (host step's specs json) and ML4_CAPACITY_CACHE (the ML4 4x4 cache)")
    specs = C.read_specs(Path(specs_path))
    cfg = mistral_large_4_hf_config(max_seq=max_seq_len)
    out = {
        "max_seq_len": max_seq_len,
        "chunk": chunk,
        "mode": mode,
        "probe_layers": list(probe_layers),
        "steps": [],
        "squeeze": [],
    }

    def step(what):
        v = {
            "dram": _mem_view(mesh_device, ttnn.BufferType.DRAM),
            "l1": _mem_view(mesh_device, ttnn.BufferType.L1),
            "l1_small": _mem_view(mesh_device, ttnn.BufferType.L1_SMALL),
            "lowest_l1": mesh_device.lowest_occupied_compute_l1_address(),
        }
        out["steps"].append({"what": what, **v})
        d, l1 = v["dram"], v["l1"]
        logger.info(
            f"[capacity] {what}: DRAM allocated {d['allocated_per_bank'] / 2**20:.0f} MiB/bank, largest free "
            f"{d['largest_free_per_bank'] / 2**20:.0f} MiB/bank of {d['total_per_bank'] / 2**20:.0f}; L1 allocated "
            f"{l1['allocated_per_bank'] / 2**10:.0f} KiB/bank of {l1['total_per_bank'] / 2**10:.0f}, lowest occupied "
            f"L1 {v['lowest_l1']}; L1_SMALL allocated {v['l1_small']['allocated_per_bank']} of "
            f"{v['l1_small']['total_per_bank']} B/bank"
        )
        return v

    def save():
        log_dir = os.environ.get("ML4_CAPACITY_OUT")
        if log_dir:
            p = Path(log_dir) / f"capacity-moe-forward-{mode}-{max_seq_len}-{len(probe_layers)}l.json"
            p.write_text(json.dumps(out, indent=1, default=str))

    step("empty mesh")
    others = [l for l in range(36) if l not in probe_layers]
    held = _rank_weight_stand_ins(mesh_device, specs, cfg, others, with_globals=True)
    step(f"stand-in weights of the other {len(others)} layers + embedding")
    # the rest of the rank's KV, by the model's own constructor (layers 0-35 all own their KV)
    rest_kv = MistralLarge4Adapter().allocate_kv_cache(
        mesh_device=mesh_device, hf_config=cfg, params=_rank_params(0, 36 - len(probe_layers), max_seq_len, 1, chunk)
    )
    step(f"KV caches of {36 - len(probe_layers)} layers")

    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(max_seq_len))
    adapter = MistralLarge4Adapter()
    hf_config = adapter.load_hf_config()
    params = _rank_params(
        probe_layers[0],
        len(probe_layers),
        max_seq_len,
        1,
        chunk,
        weight_cache_path=_linked_layers(Path(cache), probe_layers, tmp_path / "cache"),
        use_trace=mode == "traced",
        sp_axis=0,
        tp_axis=1,
    )
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf_config, params=params)
    built = step(f"runtime of layers {list(probe_layers)} built from the cache")
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf_config, params=params)
    step("their KV caches: the rank is resident")
    runtime.compile(kv)
    ttnn.synchronize_device(mesh_device)
    step("compiled (one warm forward)")
    real_weights = sum(C.total_bytes(C.layer_specs(Path(cache), l)) for l in probe_layers)  # per chip, all 8 banks
    out["probe_cached_weight_bytes_per_chip"] = real_weights
    save()

    if mode == "traced":
        runtime.capture_trace(kv)
        ttnn.synchronize_device(mesh_device)
        step("trace captured")
        out["trace_bytes"] = runtime._controller.trace_bytes()
        logger.info(f"[capacity] trace {out['trace_bytes'] / 2**20:.1f} MiB of the {TRACE_REGION >> 20} MiB region")
        save()
        runtime.release_trace()
        del runtime, kv, rest_kv, held
        return

    start = max_seq_len - chunk
    shape = runtime.make_placeholder_activation().shape

    def forward():
        x = ttnn.from_torch(
            torch.randn(tuple(shape), dtype=torch.bfloat16),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        y = runtime.prefill_chunk(x, kv, slot_id=0, actual_start=start, actual_end=max_seq_len)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(y)

    forward()
    step(f"forward of the chunk at [{start}, {max_seq_len})")
    save()
    for mib in SQUEEZE_MIB:
        free = _mem_view(mesh_device, ttnn.BufferType.DRAM)["largest_free_per_bank"]
        if free <= mib * 2**20:
            continue
        filler = _filler(mesh_device, free - mib * 2**20)
        left = _mem_view(mesh_device, ttnn.BufferType.DRAM)["largest_free_per_bank"]
        try:
            forward()
            ok, err = True, None
        except Exception as e:  # the allocator's out-of-memory error: the answer, not a test failure
            ok, err = False, str(e).splitlines()[0][:300]
        finally:
            del filler
        out["squeeze"].append({"left_mib": mib, "largest_free_left": left, "ok": ok, "error": err})
        logger.info(f"[capacity] squeeze: {left / 2**20:.0f} MiB/bank largest free left -> {'ok' if ok else err}")
        save()
        if not ok:
            break
    forward()  # the device still runs a forward after a refused one
    step("forward after the squeeze")
    save()
    del runtime, kv, rest_kv, held
