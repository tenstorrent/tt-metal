# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reload pipeline on the 4x4 tray half.

* E2 on device: tensors read off the mesh, dumped and loaded back land on the same chips with the same bits, for a
  bf16 TILE activation, uint32 ROW_MAJOR indices and an fp8_e4m3 ROW_MAJOR KV record holding every fp8 byte pattern
  (subnormals, 0x7F and 0xFF included), each with different values on every chip and a replicated topology label for
  the tails (the runtime's placeholders are made ReplicateTensorToMesh, and dump_tensor would refuse or collapse such
  a tensor).
* A device-made fp8 record holding subnormal bytes crosses both hand-offs unchanged: in memory (HostBoundaries) and
  through the dump (DiskBoundaries' write_boundary / read_boundary).
* The stage teardown (AdapterStageBuilder, the production builder; the synthetic one subclasses it, overriding only
  construct_runtime and allocate_kv_caches): a build of real ML4 MoE layers from the cache at the manifest's 1M
  window and its teardown return DRAM to the pre-build view, up to a per-build residue allowance smaller than the
  stage's KV caches, so a teardown that kept them fails.
* I1 / E1: a reduced synthetic stack (KV sharing across the cuts, test_kv_sharing_pipeline's) run through the
  reload driver split into stages, boundaries in memory, equals the undivided stack bit for bit, and every stage's
  teardown returns DRAM to its pre-build state.
"""

from __future__ import annotations

import pytest
import torch
from loguru import logger
from ttnn.device import is_blackhole

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tests.test_mla import _ML4_FABRIC_PAYLOAD
from models.demos.deepseek_v3_d_p.tt.runners import reload_pipeline as R

MESH = (4, 4)


def _mesh_tensor(mesh, per_chip, dtype, layout, replicated_label=False):
    """``per_chip[i]`` on chip i (row-major coordinates). ``replicated_label``: built as the runtime builds a
    placeholder (ReplicateTensorToMesh) and then overwritten chip by chip, so its label says 'replicated' while its
    chips differ."""
    host = ttnn.from_host_shards(
        [ttnn.from_torch(t, dtype=dtype, layout=layout) for t in per_chip], ttnn.MeshShape(*MESH)
    )
    t = ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if not replicated_label:
        return t
    rep = ttnn.from_torch(
        torch.zeros(per_chip[0].shape, dtype=per_chip[0].dtype),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    ttnn.copy(t, rep)
    return rep


def _per_chip_torch(t):
    return [ttnn.to_torch(s) for s in R.per_chip_shards(t)]


def _bits(x):
    return x.view(torch.int16) if x.dtype == torch.bfloat16 else x


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param(MESH, marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 tray half")
def test_device_boundary_round_trip(mesh_device, tmp_path):
    n = MESH[0] * MESH[1]
    g = torch.Generator().manual_seed(11)
    act = [(torch.randn(1, 1, 64, 96, generator=g) * 2.0 ** (c - 8)).to(torch.bfloat16) for c in range(n)]
    idx = [torch.randint(0, 2**32, (1, 1, 32, 64), generator=g, dtype=torch.int64).to(torch.uint32) for c in range(n)]
    act_t = _mesh_tensor(mesh_device, act, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    idx_t = _mesh_tensor(mesh_device, idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, replicated_label=True)
    # the fp8 record: every byte pattern (subnormals, -0, 0x7F and 0xFF included) eight times, in a different order on
    # every chip, placed on the device and read back through the composer before any dump, so the expected bytes do
    # not come from the dump's own path
    raw = [torch.randperm(256 * 8, generator=g).remainder(256).to(torch.uint8).reshape(1, 1, 64, 32) for c in range(n)]
    rec_t = ttnn.to_device(
        ttnn.from_host_shards(R._fp8_from_chip_bytes(raw), ttnn.MeshShape(*MESH)),
        mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert rec_t.dtype == ttnn.fp8_e4m3 and rec_t.layout == ttnn.ROW_MAJOR_LAYOUT
    want_rec = R._fp8_chip_bytes(R.per_chip_shards(rec_t), MESH, mesh_device)
    assert all(torch.equal(a, b) for a, b in zip(want_rec, raw)), "fp8 bytes changed on the way to the device"
    chunks = [PrefillChunk(0, 0, 2560)]
    d = R.boundary_dir(tmp_path, 0, 45, 0)
    R.write_boundary(d, chunks, act_t, [("indexer_indices", idx_t), ("kv_record", rec_t)], MESH)
    got = R.read_boundary(d, mesh_device, expect_tails=["indexer_indices", "kv_record"])
    assert got.chunks == chunks
    assert got.activation.storage_type() == ttnn.StorageType.DEVICE
    for i, (a, b) in enumerate(zip(_per_chip_torch(got.activation), act)):
        assert torch.equal(_bits(a), _bits(b)), f"activation chip {i}"
    for i, (a, b) in enumerate(zip(_per_chip_torch(got.tails[0][1]), idx)):
        assert torch.equal(a, b), f"indices chip {i}"
    rec = got.tails[1][1]
    assert rec.dtype == ttnn.fp8_e4m3 and rec.layout == ttnn.ROW_MAJOR_LAYOUT
    for i, (a, b) in enumerate(zip(R._fp8_chip_bytes(R.per_chip_shards(rec), MESH, mesh_device), raw)):
        assert torch.equal(a, b), f"kv record chip {i}"
    m = (d / R.CHUNKS_FILE).read_text()
    assert '"stored_as": "uint8 bytes"' in m


@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param(MESH, marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"), id="4x4")],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 tray half")
def test_device_fp8_bytes_cross_in_memory_and_through_the_dump(mesh_device, tmp_path):
    """An fp8_e4m3 ROW_MAJOR tensor made on the device (typecast), holding subnormal bytes (which from_torch cannot
    make from float32): HostBoundaries and the dump both hand it to the mesh again with every byte unchanged."""
    n = MESH[0] * MESH[1]
    g = torch.Generator().manual_seed(5)
    # magnitudes from 2^-10 (fp8 subnormals: 2^-9 .. 7 * 2^-9) up to 2^4, both signs, different on every chip
    vals = [
        (torch.sign(torch.randn(1, 1, 32, 64, generator=g)) * 2.0 ** (torch.rand(1, 1, 32, 64, generator=g) * 14 - 10))
        * (1 + c / 64)
        for c in range(n)
    ]
    bf = _mesh_tensor(mesh_device, [v.to(torch.bfloat16) for v in vals], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    rec = ttnn.typecast(bf, ttnn.fp8_e4m3)  # (fp8_e4m3 is ROW_MAJOR only)
    assert rec.dtype == ttnn.fp8_e4m3 and rec.layout == ttnn.ROW_MAJOR_LAYOUT
    want = R._fp8_chip_bytes(R.per_chip_shards(rec), MESH, mesh_device)
    subnormal = [*range(0x01, 0x08), *range(0x81, 0x88)]
    sub = [int(sum((w == b).sum() for b in subnormal)) for w in want]
    logger.info(f"[reload] device fp8 record: subnormal bytes per chip {sub}")
    assert min(sub) > 0, "the device typecast made no subnormal bytes: the test would prove nothing"
    act = _mesh_tensor(mesh_device, _activation_chips(n), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    chunks = [PrefillChunk(0, 0, 2560)]

    held = R.HostBoundaries()
    held.write((0, 36, 0), chunks, act, [("kv_record", rec)], MESH)
    got = held.read((0, 36, 0), mesh_device, expect_tails=["kv_record"])
    assert got.tails[0][1].storage_type() == ttnn.StorageType.DEVICE
    for c, (a, b) in enumerate(zip(R._fp8_chip_bytes(R.per_chip_shards(got.tails[0][1]), MESH, mesh_device), want)):
        assert torch.equal(a, b), f"chip {c}: fp8 bytes changed in the in-memory hand-off"

    d = R.boundary_dir(tmp_path, 0, 36, 0)
    R.write_boundary(d, chunks, act, [("kv_record", rec)], MESH)
    got = R.read_boundary(d, mesh_device, expect_tails=["kv_record"])
    assert got.tails[0][1].storage_type() == ttnn.StorageType.DEVICE
    for c, (a, b) in enumerate(zip(R._fp8_chip_bytes(R.per_chip_shards(got.tails[0][1]), MESH, mesh_device), want)):
        assert torch.equal(a, b), f"chip {c}: fp8 bytes changed in the dump round trip"


def _activation_chips(n):
    g = torch.Generator().manual_seed(3)
    return [torch.randn(1, 1, 64, 96, generator=g).to(torch.bfloat16) for _ in range(n)]


# ----------------------------------------------------------------------------------------------------------------
# I1 / E1: synthetic split through the driver == undivided, and no DRAM left behind by a teardown
# ----------------------------------------------------------------------------------------------------------------

# The ML4 device parameters test_kv_sharing_pipeline opens its 4x4 stack with (tests/test_mla_kv_sharing.py).
DEVICE_PARAMS = torus_x_device_params(
    fabric_payload_size=_ML4_FABRIC_PAYLOAD,
    l1_small_size=MistralLarge4Config.L1_SMALL_SIZE,
    trace_region_size=16 * 1024 * 1024,
)
NUM_LAYERS = 6
SPLIT = [3, 1, 2]
CHUNK = 1024
CACHE_SEQ = 3 * CHUNK
FORWARDS = [
    [PrefillChunk(0, 0, CHUNK), PrefillChunk(1, 0, CHUNK)],
    [PrefillChunk(0, CHUNK, 2 * CHUNK), PrefillChunk(1, CHUNK, 2 * CHUNK - 512)],
    [PrefillChunk(0, 2 * CHUNK, 3 * CHUNK - 512), PrefillChunk(0, 0, 0)],
]


def _runtime_has_tail_list():
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    return hasattr(TtPrefillRuntime, "inbound_tails") and hasattr(TtPrefillRuntime, "outbound_tail_tensors")


class SyntheticStageBuilder(R.AdapterStageBuilder):
    """Stages of a reduced synthetic GLM-5.3-shaped stack, constructed as TtPrefillRuntime directly (no checkpoint
    behind the adapter path); build, release and teardown are AdapterStageBuilder's, the ones a real run uses. The
    state dict is the same for every split."""

    def __init__(self, mesh_device, config, model_cfg, state_dict, topology, dram_log):
        from models.demos.common.prefill.adapter import PrefillRunParams

        params = PrefillRunParams(
            mesh_shape=tuple(mesh_device.shape),
            num_layers=NUM_LAYERS,
            first_layer_idx=0,
            is_first_rank=True,
            is_last_rank=False,
            max_seq_len=CACHE_SEQ,
            chunk_size=CHUNK,
            num_users=2,
            capacity_factor=8,
            num_links=1,
            gate_mode_name="GPT_DEVICE",
            kv_only_last_layer=False,
            weight_cache_path=None,
            tp_shard_kv=True,
            use_trace=False,
        )
        super().__init__(None, mesh_device, config, params, dram_log=dram_log)
        self.model_cfg, self.state_dict, self.topology = model_cfg, state_dict, topology

    def construct_runtime(self, params):
        from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime, TtPrefillRuntimeConfig
        from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

        cfg = TtPrefillRuntimeConfig(
            num_layers=params.num_layers,
            max_seq_len=CACHE_SEQ,
            mesh_shape=self.mesh_shape,
            chunk_size=CHUNK,
            forward_tokens_budget=2 * CHUNK,
            num_users=2,
            sp_axis=0,
            tp_axis=1,
            topology=self.topology,
            model_cfg=self.model_cfg,
            sparse_kv_cache_format=MlaKvCacheFormat.SCALED_FP8,
            use_trace=False,
            tp_shard_kv=True,
            first_layer_idx=params.first_layer_idx,
            is_first_rank=params.is_first_rank,
            is_last_rank=False,
        )
        first, end = params.first_layer_idx, params.first_layer_idx + params.num_layers
        layers = {
            "embed_weight": self.state_dict["embed_weight"],
            "layers": [dict(l) for l in self.state_dict["layers"][first:end]],
        }
        return TtPrefillRuntime(self.mesh_device, self.hf_config, layers, cfg)

    def allocate_kv_caches(self, params, runtime):
        from models.demos.deepseek_v3_d_p.tests.test_kv_sharing_pipeline import _caches
        from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches

        return MlaKvCaches(
            *_caches(self.hf_config, self.mesh_device, params.num_layers, runtime.config.cache_num_users)
        )


def _synthetic_builder(mesh_device, device_params, views):
    from models.demos.deepseek_v3_d_p.tests.glm_synthetic_weights import glm_random_transformer_state_dict
    from models.demos.deepseek_v3_d_p.tests.test_kv_sharing_pipeline import _config, _DenseGLM53Config
    from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

    config = _config()
    state_dict = glm_random_transformer_state_dict(config, _DenseGLM53Config, NUM_LAYERS)
    builder = SyntheticStageBuilder(
        mesh_device,
        config,
        _DenseGLM53Config,
        state_dict,
        per_axis_topology(device_params["fabric_config"]),
        _dram_recorder(mesh_device, views),
    )
    return builder, config


# DRAM a bank a stage's build and teardown leave allocated beyond the mesh's TT_CCL (per-mesh, shared by design;
# sparse MLA's KV-prefix gather scratch alone is 101 MiB a bank at the 1M window, allocated by the first stage and
# reused by the next). Measured (dev15-dev24, B a bank):
# * every build: 177-183 KB for one ML4 MoE layer, 529-541 KB for two, 24-33 KB for a synthetic stage; rebuilding the
#   same stage leaves the same bytes again (proposed work item). Allowed: RESIDUE_PER_LAYER a layer, above 270 KB.
# * the first build on a mesh, more: 1.0-1.6 MB at an 8K window, 6.4-7.5 MB at the 1M window, which later builds
#   reuse. Not in Python-held tensors, the program cache or TT_CCL; not attributed. Allowed: RESIDUE_FIRST_BUILD once.
RESIDUE_PER_LAYER = 384 * 2**10
RESIDUE_FIRST_BUILD = 10 * 2**20


def _tt_ccl_dram_per_bank(mesh_device) -> int:
    """DRAM a bank held by the mesh's TT_CCL (tt_ccl.get_tt_ccl, cached per mesh and shared by every runtime built
    on it by design): its persistent buffers, e.g. sparse MLA's window-sized KV-prefix gather scratch, which a stage
    allocates on first use and a later stage with the same window reuses."""
    from models.demos.deepseek_v3_d_p.tt import tt_ccl

    ccl = tt_ccl._tt_ccl_cache.get(mesh_device.id())
    if ccl is None:
        return 0
    held, stack, seen = set(), [vars(ccl)], set()
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, ttnn.Tensor):
            if o.storage_type() == ttnn.StorageType.DEVICE and o.is_allocated():
                held.add(o.buffer_address())
        elif isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple, set)):
            stack.extend(o)
    return sum(
        b.max_size_per_bank
        for b in ttnn._ttnn.reports.get_buffers(mesh_device)
        if b.buffer_type == ttnn.BufferType.DRAM and b.address in held
    )


def _dram_recorder(mesh_device, views: list):
    """AdapterStageBuilder's dram_log for the tests: the DRAM view plus what the mesh's TT_CCL holds of it."""

    def record(what, view):
        views.append((what, {**view, "tt_ccl_per_bank": _tt_ccl_dram_per_bank(mesh_device)}))

    return record


def _teardown_residues(views, layer_counts: list) -> list:
    """Per stage build in ``views`` (_dram_recorder's, in order): the residue its teardown left beyond what the
    mesh's TT_CCL grew by (per-mesh state a later stage reuses, logged as tt_ccl_growth), the allowance for its
    layers, and the DRAM a bank its KV caches held (the view after them less the view after the runtime). Logged."""
    labels = [w.split(" ", 2)[2] for w, _ in views]
    builds = len(layer_counts)
    assert labels == ["before build", "runtime", "kv caches", "built", "torn down"] * builds, labels
    rows = []
    for b, layers in enumerate(layer_counts):
        stage_views = [v for _, v in views[5 * b : 5 * b + 5]]
        before, runtime, kv, _, after = (v["allocated_per_bank"] for v in stage_views)
        tt_ccl_growth = stage_views[4]["tt_ccl_per_bank"] - stage_views[0]["tt_ccl_per_bank"]
        rows.append(
            {
                "layers": layers,
                "residue": after - before - tt_ccl_growth,
                "tt_ccl_growth": tt_ccl_growth,
                "allowance": (RESIDUE_FIRST_BUILD if b == 0 else 0) + RESIDUE_PER_LAYER * layers,
                "kv_caches": kv - runtime,
            }
        )
    logger.info(f"[reload] per stage build, B a bank (residue left by teardown, TT_CCL growth, allowance, KV): {rows}")
    return rows


def _live_device_tensors(min_bytes: int = 2**20) -> list:
    """Python-held device tensors of at least ``min_bytes`` a chip, largest first, each with what refers to it (an
    object's attribute, or a list/tuple and what holds that), up to three levels: who holds DRAM a teardown left."""
    import gc

    # ttnn.Tensor (nanobind) is not gc-tracked: find tensors as the referents of tracked containers.
    seen, candidates = set(), []
    for o in gc.get_objects():
        for t in gc.get_referents(o):
            if isinstance(t, ttnn.Tensor) and id(t) not in seen:
                seen.add(id(t))
                candidates.append(t)
    tensors = [
        t
        for t in candidates
        if isinstance(t, ttnn.Tensor)
        and t.storage_type() == ttnn.StorageType.DEVICE
        and t.is_allocated()
        and t.spec.compute_packed_buffer_size_bytes() >= min_bytes
    ]
    mine = {id(tensors)}

    def holders(obj, depth):
        out = []
        for r in gc.get_referrers(obj):
            if id(r) in mine:
                continue
            if isinstance(r, dict):
                key = next((k for k, v in r.items() if v is obj), "?")
                for o in gc.get_referrers(r):
                    if getattr(o, "__dict__", None) is r:
                        up = holders(o, depth - 1) if depth > 1 else []
                        out.append(f"{type(o).__qualname__}.{key}" + (f" <- {up}" if up else ""))
            elif isinstance(r, (list, tuple)):
                up = holders(r, depth - 1) if depth > 1 else []
                out.append(f"{type(r).__name__}" + (f" <- {up}" if up else ""))
        return out[:3]

    tensors.sort(key=lambda t: -t.spec.compute_packed_buffer_size_bytes())
    return [
        (t.spec.compute_packed_buffer_size_bytes(), tuple(t.shape), str(t.dtype), holders(t, 3)) for t in tensors[:12]
    ]


def _assert_no_leak(views, layer_counts: list) -> list:
    """Every teardown returns DRAM to the view before that stage's build, up to the per-build residue allowance."""
    rows = _teardown_residues(views, layer_counts)
    if not all(0 <= r["residue"] <= r["allowance"] for r in rows):
        logger.error(f"[reload] device tensors still held, B a chip (shape, dtype, held by): {_live_device_tensors()}")
    assert all(0 <= r["residue"] <= r["allowance"] for r in rows), f"a stage teardown left DRAM allocated: {rows}"
    return rows


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            MESH,
            DEVICE_PARAMS,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"),
            id="4x4",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 tray half")
@pytest.mark.timeout(0)
def test_stage_teardown_returns_dram(monkeypatch, tmp_path, mesh_device, device_params):
    """AdapterStageBuilder as a reload run uses it (build_runtime from the real ML4 cache, the adapter's DSA KV
    caches, compile, then teardown), over three stages (MoE layers 1, 2, then 1 again) at the manifest's 1M window:
    each teardown leaves the DRAM view it found before the build (net of the mesh's TT_CCL), up to the per-build
    residue allowance, and on the rebuilt stages that allowance is below what the stage's KV caches hold (7 MB a
    bank a layer), so a teardown that kept them fails (the first build's allowance holds the mesh's first-use state). (A kept eager forward output, 0.2 MiB a bank, is below the residue's resolution: the driver's references
    are the host test's, test_driver_keeps_no_reference_to_a_torn_down_stage.)"""
    import os

    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

    root = os.environ.get(MistralLarge4Adapter.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {MistralLarge4Adapter.ttnn_cache_env} to the root of the prepared Mistral Large 4 cache")
    linked = _linked_ml4_cache(monkeypatch, tmp_path, root)
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(ML4_WINDOW))
    adapter = MistralLarge4Adapter()
    views = []
    builder = R.AdapterStageBuilder(
        adapter,
        mesh_device,
        adapter.load_hf_config(),
        _ml4_params(linked),
        dram_log=_dram_recorder(mesh_device, views),
    )
    for stage in (R.StageSpec(0, 1, 1), R.StageSpec(1, 2, 1), R.StageSpec(0, 1, 1)):
        builder.teardown(builder.build(stage))
    rows = _assert_no_leak(views, [1, 1, 1])
    assert all(r["allowance"] < r["kv_caches"] for r in rows[1:]), f"the allowance would pass a kept KV cache: {rows}"


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            MESH,
            DEVICE_PARAMS,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"),
            id="4x4",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 tray half")
@pytest.mark.timeout(0)
def test_reload_split_matches_undivided(mesh_device, device_params, tmp_path):
    if not _runtime_has_tail_list():
        pytest.skip("needs the runtime's boundary tails as a list (tt_metal_tracker-5nmd.2.7)")
    views = []
    builder, config = _synthetic_builder(mesh_device, device_params, views)
    ids = {
        u: torch.randint(0, config.vocab_size, (CACHE_SEQ,), generator=torch.Generator().manual_seed(7 + u)).tolist()
        for u in range(2)
    }

    def run(counts):
        stages, first = [], 0
        for i, n in enumerate(counts):
            stages.append(R.StageSpec(i, first, n))
            first += n
        pipe = R.ReloadPipeline(builder, stages, R.HostBoundaries())
        pipe.run_pass(0, FORWARDS, ids)
        return [pipe.final_hidden(0, f) for f in range(len(FORWARDS))]

    whole = run([NUM_LAYERS])
    split = run(SPLIT)
    for f, (a, b) in enumerate(zip(whole, split)):
        for c, (x, y) in enumerate(zip(_per_chip_torch(a.activation), _per_chip_torch(b.activation))):
            assert torch.equal(_bits(x), _bits(y)), f"forward {f} chip {c}: split != undivided"
    _assert_no_leak(views, [NUM_LAYERS, *SPLIT])


# ----------------------------------------------------------------------------------------------------------------
# Mistral Large 4 from the real cache through the Mode R driver, stages in one process, boundaries in memory
# ----------------------------------------------------------------------------------------------------------------

PROMPT = "The capital of France is"  # raw completion after BOS: the CPU oracle's top-1 is " Paris"
PARIS_ID = 13125  # oracle logits: " Paris" 28.52, runner-up 25.96 (reference/mistral_large_4/run_prompt.py)


def _ml4_manifest() -> dict:
    """mistral_large_4_4x4.json's env: the window and chunk a Mode C run binds, so a Mode R run here runs the same."""
    import json
    from pathlib import Path

    path = Path(__file__).parents[1] / "tt" / "runners" / "manifests" / "mistral_large_4_4x4.json"
    return json.loads(path.read_text())["env"]


ML4_WINDOW, ML4_CHUNK = int(_ml4_manifest()["PREFILL_MAX_SEQ_LEN"]), int(_ml4_manifest()["PREFILL_CHUNK_SIZE"])


def _linked_ml4_cache(monkeypatch, tmp_path, root):
    """The prepared 4x4 cache under ``root`` as a directory of symlinks: whatever start-up writes lands in
    tmp_path, never in the shared cache."""
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

    monkeypatch.setenv("PREFILL_TTNN_CACHE", root)
    real = MistralLarge4Adapter().weight_cache_path(MESH, 0)
    linked = tmp_path / "cache"
    linked.mkdir()
    for f in real.iterdir():
        (linked / f.name).symlink_to(f)
    return linked


def _ml4_params(cache):
    from models.demos.common.prefill.adapter import PrefillRunParams

    return PrefillRunParams(
        mesh_shape=MESH,
        num_layers=1,  # (each stage's own: AdapterStageBuilder.stage_params)
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=False,
        max_seq_len=ML4_WINDOW,
        chunk_size=ML4_CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=False,
        weight_cache_path=cache,
        sp_axis=0,
        tp_axis=1,
        tp_shard_kv=True,
        use_trace=False,
    )


def _kvpe_rows(mesh_device, built, rows: int) -> dict:
    """User 0's raw KVPE cache rows of tokens [0, rows) for every layer of a built stage, as stored (the bytes a
    Mode C run's migration table reads at the same positions): {global layer: [rows, row width]}. Tokens [0, rows)
    are the first rows of stripe 0, chip (0, 0) (SP on axis 0), when rows <= chunk / (sp * tp): only that chip's
    cache is read back. ttnn reads fp8 to torch only through a mesh composer (as reload_pipeline._fp8_chip_bytes),
    so the chip's host shard is composed as a one-chip mesh."""
    storage = built.kv_caches.kvpe.storage
    assert rows <= ML4_CHUNK // (MESH[0] * MESH[1]), rows
    one = ttnn.MeshShape(1, 1)
    shard = ttnn.from_host_shards([ttnn.from_device(ttnn.get_device_tensors(storage)[0])], one)
    composer = ttnn.create_mesh_composer(mesh_device, ttnn.MeshComposerConfig(dims=[0, 1], mesh_shape_override=one))
    chip = ttnn.to_torch(shard, mesh_composer=composer)  # [slots (user-major), 1, rows a chip, row width]
    first = built.spec.first_layer
    return {first + l: chip[l, 0, :rows].clone() for l in range(built.spec.num_layers)}


def _raw(t: torch.Tensor) -> torch.Tensor:
    """A tensor's bytes, whatever its dtype (fp8, bf16)."""
    return t.contiguous().view(torch.uint8)


def _assert_kvpe_written(kvpe: dict) -> None:
    """Every recorded prompt row holds a non-zero byte: the rows were written by the forward, not read from the
    zero-initialised cache (a wrong slot or row would compare equal on both sides of a split == whole check)."""
    assert kvpe, "no KVPE rows were recorded"
    unwritten = {
        layer: (_raw(rows).reshape(rows.shape[0], -1) == 0).all(dim=1).nonzero().flatten().tolist()
        for layer, rows in kvpe.items()
    }
    unwritten = {layer: rows for layer, rows in unwritten.items() if rows}
    assert not unwritten, f"KVPE rows all zero bytes (unwritten) per layer: {unwritten}"


class KvRecordingStageBuilder(R.AdapterStageBuilder):
    """AdapterStageBuilder that keeps user 0's raw KVPE rows of the first ``rows`` tokens of every layer before the
    production teardown runs (``self.kvpe``): the Mode R side of the Mode C KV comparison."""

    def __init__(self, *args, rows: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.rows = rows
        self.kvpe: dict = {}

    def teardown(self, built: R.BuiltStage) -> None:
        self.kvpe.update(_kvpe_rows(self.mesh_device, built, self.rows))
        super().teardown(built)


@pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            MESH,
            torus_x_device_params(
                fabric_payload_size=_ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH, topology="mesh-4x4"),
            id="4x4",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "counts, whole",
    [
        pytest.param([2, 2], [4], id="layers0-4-split-equals-whole"),  # E3: real weights, a cheap rung first
        pytest.param([36, 36], None, id="mode-r-2x36"),
    ],
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole 4x4 tray half")
@pytest.mark.timeout(0)
def test_ml4_prompt_through_stages(monkeypatch, tmp_path, mesh_device, device_params, counts, whole):
    """The raw prompt BOS + PROMPT through Mistral Large 4's layers as stages of ``counts`` layers, built one at a
    time on this tray half from the real 4x4 cache (AdapterStageBuilder, the runner's build), the activation and
    the tails (indexer indices, the scaled-FP8 KV record) handed over in memory (HostBoundaries).

    ``whole``: the same layers as one stage must give the same last hidden state bit for bit (E3). The full 72
    layers (``mode-r-2x36``: Mode R, two 36-layer stages one after the other on one tray half, the Mode R evidence;
    the Mode C Paris run is the prefill runner under tt-run over both tray halves): the host tail (final norm, LM
    head, soft cap) of the last token gives " Paris" as top-1, as the CPU oracle does. The teardown residues are
    logged, not asserted (test_stage_teardown_returns_dram and test_reload_split_matches_undivided own that). With
    RELOAD_KV_RECORD_OUT set, the 72-layer case saves every layer's raw KVPE rows of the prompt there, for the Mode C
    run's exported KV to be compared with (scripts in the reload work item). The window and chunk are the manifest's,
    as a Mode C run binds them."""
    import os

    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.ffn import ml4_final_logits
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter

    if not _runtime_has_tail_list():
        pytest.skip("needs the runtime's boundary tails as a list and ML4 KV sharing (tt_metal_tracker-5nmd.2.7)")
    root = os.environ.get(MistralLarge4Adapter.ttnn_cache_env)
    if not root:
        pytest.skip(f"set {MistralLarge4Adapter.ttnn_cache_env} to the root of the prepared Mistral Large 4 cache")
    linked = _linked_ml4_cache(monkeypatch, tmp_path, root)
    monkeypatch.setenv("PREFILL_MAX_SEQ_LEN", str(ML4_WINDOW))
    adapter = MistralLarge4Adapter()
    hf_config = adapter.load_hf_config()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter.hf_model_path)
    tokens = [tokenizer.bos_token_id] + tokenizer(PROMPT, add_special_tokens=False)["input_ids"]
    chunk = PrefillChunk(0, 0, len(tokens))
    logger.info(f"[reload] prompt tokens {tokens}")
    views = []
    builder = KvRecordingStageBuilder(
        adapter,
        mesh_device,
        hf_config,
        _ml4_params(linked),
        dram_log=_dram_recorder(mesh_device, views),
        rows=len(tokens),
    )

    def last_row(stage_counts):
        stages, first = [], 0
        for i, n in enumerate(stage_counts):
            stages.append(R.StageSpec(i, first, n))
            first += n
        pipe = R.ReloadPipeline(builder, stages, R.HostBoundaries())
        pipe.run_pass(0, [[chunk]], {0: tokens})
        act = pipe.final_hidden(0, 0).activation
        return act, R.hidden_rows(act, [chunk], ML4_CHUNK, MESH, 0, [(0, len(tokens) - 1)])

    act, row = last_row(counts)
    _teardown_residues(views, counts)
    kv_out = os.environ.get("RELOAD_KV_RECORD_OUT")
    if kv_out and whole is None:
        _assert_kvpe_written(builder.kvpe)
        torch.save({"tokens": tokens, "kvpe": builder.kvpe}, kv_out)
        logger.info(f"[reload] KVPE rows of tokens [0, {len(tokens)}) of {len(builder.kvpe)} layers -> {kv_out}")
    if whole is not None:
        split_kvpe, builder.kvpe = builder.kvpe, {}
        whole_act, _ = last_row(whole)
        for c, (x, y) in enumerate(zip(_per_chip_torch(act), _per_chip_torch(whole_act))):
            assert torch.equal(_bits(x), _bits(y)), f"chip {c}: split != whole"
        assert sorted(split_kvpe) == sorted(builder.kvpe) == list(range(sum(counts))), (
            split_kvpe.keys(),
            builder.kvpe.keys(),
        )
        _assert_kvpe_written(split_kvpe)
        for layer, rows in split_kvpe.items():
            assert torch.equal(_raw(rows), _raw(builder.kvpe[layer])), f"layer {layer} KVPE: split != whole"
        return
    ckpt = ML4Checkpoint(adapter.hf_model_path, dtype=torch.float32)
    logits = ml4_final_logits(ckpt.dims, row.float()[None], ckpt.final_norm(), ckpt.lm_head())[0, 0]
    top = logits.topk(5)
    logger.info(
        f"[reload] top-5 next tokens "
        f"{[(tokenizer.decode([i]), round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]}"
    )
    assert top.indices[0].item() == PARIS_ID, "the next token is not ' Paris'"
