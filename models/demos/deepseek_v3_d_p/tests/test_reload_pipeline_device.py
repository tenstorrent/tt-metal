# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reload pipeline on the 4x4 tray half.

* E2 on device: tensors read off the mesh, dumped and loaded back land on the same chips with the same bits, for a
  bf16 TILE activation, uint32 ROW_MAJOR indices and an fp8_e4m3 ROW_MAJOR KV record holding every byte pattern the reload can rebuild (a record holding an fp8
  subnormal or 0xFF byte is refused at the dump and on reload: the host tests), each with different values on every chip and a replicated topology label for the tails (the
  runtime's placeholders are made ReplicateTensorToMesh, and dump_tensor would refuse or collapse such a tensor).
* The in-memory hand-off (HostBoundaries) carries a device-made fp8 record holding subnormal bytes unchanged, and
  the dump refuses that record.
* The stage teardown (AdapterStageBuilder, which the synthetic builder subclasses): a build and teardown returns
  DRAM to its pre-build view.
* I1 / E1 (needs the runtime's boundary tails as a list, tt_metal_tracker-5nmd.2.7; skipped before it merges): a
  reduced synthetic stack run through the reload driver split into stages equals the undivided stack bit for bit,
  and every stage's teardown returns DRAM to its pre-build state.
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
    # the fp8 record: every byte pattern the reload can rebuild (NaN, -0 included), different on every chip,
    # placed on the device and read back through the composer before any dump, so the expected bytes do not come
    # from the dump's own conversion path
    ok = torch.tensor([b for b in range(256) if b not in R.FP8_HOST_UNREPRESENTABLE], dtype=torch.uint8)
    raw = [ok[torch.randint(0, len(ok), (1, 1, 64, 32), generator=g)] for c in range(n)]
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
def test_device_fp8_bytes_cross_in_memory_and_are_refused_by_the_dump(mesh_device, tmp_path, expect_error):
    """An fp8_e4m3 ROW_MAJOR tensor made on the device (typecast), holding subnormal bytes the host cannot make:
    HostBoundaries hands it to the mesh again with every byte unchanged; the dump refuses it and writes nothing."""
    n = MESH[0] * MESH[1]
    g = torch.Generator().manual_seed(5)
    # magnitudes from 2^-10 (fp8 subnormals: 2^-9 .. 7 * 2^-9) up to 2^4, both signs, different on every chip
    vals = [
        (torch.sign(torch.randn(1, 1, 32, 64, generator=g)) * 2.0 ** (torch.rand(1, 1, 32, 64, generator=g) * 14 - 10))
        * (1 + c / 64)
        for c in range(n)
    ]
    bf = _mesh_tensor(mesh_device, [v.to(torch.bfloat16) for v in vals], ttnn.bfloat16, ttnn.TILE_LAYOUT)
    rec = ttnn.to_layout(ttnn.typecast(bf, ttnn.fp8_e4m3), ttnn.ROW_MAJOR_LAYOUT)
    assert rec.dtype == ttnn.fp8_e4m3 and rec.layout == ttnn.ROW_MAJOR_LAYOUT
    want = R._fp8_chip_bytes(R.per_chip_shards(rec), MESH, mesh_device)
    sub = [int(sum((w == b).sum() for b in R.FP8_HOST_UNREPRESENTABLE)) for w in want]
    logger.info(f"[reload] device fp8 record: unrebuildable bytes per chip {sub}")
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
    with expect_error(NotImplementedError, "subnormals or 0xFF"):
        R.write_boundary(d, chunks, act, [("kv_record", rec)], MESH)
    assert not (d / R.CHUNKS_FILE).exists()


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

    def construct(self, params):
        from models.demos.deepseek_v3_d_p.tests.test_kv_sharing_pipeline import _caches
        from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import MlaKvCaches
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
        runtime = TtPrefillRuntime(self.mesh_device, self.hf_config, layers, cfg)
        caches = MlaKvCaches(
            *_caches(self.hf_config, self.mesh_device, params.num_layers, runtime.config.cache_num_users)
        )
        return runtime, caches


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
        lambda what, v: views.append((what, v)),
    )
    return builder, config


def _assert_no_leak(views, stages: int):
    """Every teardown returns DRAM to the state before that stage's build."""
    befores = [v for w, v in views if w.endswith("before build")]
    afters = [v for w, v in views if w.endswith("torn down")]
    assert len(befores) == len(afters) == stages, [w for w, _ in views]
    for b, a in zip(befores, afters):
        logger.info(
            f"[reload] DRAM allocated/bank before build {b['allocated_per_bank']} after teardown {a['allocated_per_bank']}"
        )
        assert a["allocated_per_bank"] == b["allocated_per_bank"], "a stage teardown left DRAM allocated"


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
def test_stage_teardown_returns_dram(mesh_device, device_params):
    """AdapterStageBuilder's build (compile included) and teardown, the path every reload stage takes, twice over
    the same stages: each teardown leaves the DRAM view it found before the build."""
    views = []
    builder, _ = _synthetic_builder(mesh_device, device_params, views)
    for stage in (R.StageSpec(0, 0, SPLIT[0]), R.StageSpec(1, SPLIT[0], SPLIT[1]), R.StageSpec(0, 0, SPLIT[0])):
        runtime, kv = builder.build(stage)
        builder.teardown(runtime, kv)
        del runtime, kv
    _assert_no_leak(views, 3)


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

    def run(counts, root):
        stages, first = [], 0
        for i, n in enumerate(counts):
            stages.append(R.StageSpec(i, first, n))
            first += n
        pipe = R.ReloadPipeline(builder, stages, R.DiskBoundaries(root))
        pipe.run_pass(0, FORWARDS, ids)
        return [pipe.final_hidden(0, f) for f in range(len(FORWARDS))]

    whole = run([NUM_LAYERS], tmp_path / "whole")
    split = run(SPLIT, tmp_path / "split")
    for f, (a, b) in enumerate(zip(whole, split)):
        for c, (x, y) in enumerate(zip(_per_chip_torch(a.activation), _per_chip_torch(b.activation))):
            assert torch.equal(_bits(x), _bits(y)), f"forward {f} chip {c}: split != undivided"
    _assert_no_leak(views, 1 + len(SPLIT))
