# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reload pipeline (tt/runners/reload_pipeline.py): the boundary dump contract and the stage-by-stage driver.

Host only (no device; run on a mock cluster or none):

* E2, the dump round trip: every chip's bytes come back bit for bit, for a bf16 TILE activation and uint32
  ROW_MAJOR indices with different values on every chip, chunks and tail order included; refusals of a mismatched
  receiver.
* the driver on a fake runtime: a pass split into stages through dumps equals the undivided pass bit for bit, one
  stage is live at a time, a stage keeps its KV over the pass's forwards, the receiving stage gets the sending stage's
  tails in order;
* the Mistral Large 4 plan: eight 9-layer stages and the tails each boundary carries;
* the host tail's row map (hidden_rows) for aligned and rotated chunks in a packed forward.

The fp8 ROW_MAJOR KV record is built on the host from raw bytes (every byte pattern); its read off the device is
the device test's.
"""

from __future__ import annotations

import gc
import json
import weakref

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
from models.demos.deepseek_v3_d_p.tt.runners import reload_pipeline as R

MESH = (4, 4)
N_CHIPS = MESH[0] * MESH[1]


def host_mesh_tensor(per_chip: list, dtype, layout) -> ttnn.Tensor:
    """A multi-chip host tensor holding ``per_chip[i]`` on chip i (row-major mesh coordinates), as a mesh tensor
    read back to the host."""
    return ttnn.from_host_shards(
        [ttnn.from_torch(t, dtype=dtype, layout=layout) for t in per_chip], ttnn.MeshShape(*MESH)
    )


def chips(tensor: ttnn.Tensor) -> list:
    return [ttnn.to_torch(s) for s in R.per_chip_shards(tensor)]


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def assert_same_bits(a: list, b: list):
    assert len(a) == len(b) == N_CHIPS
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.dtype == y.dtype and x.shape == y.shape, (i, x.dtype, y.dtype, x.shape, y.shape)
        assert torch.equal(_bits(x), _bits(y)), f"chip {i} differs"


def _activation(seed: int, rows: int = 64, width: int = 96) -> list:
    g = torch.Generator().manual_seed(seed)
    # bf16 values spread over the exponent range, every chip its own
    return [(torch.randn(1, 1, rows, width, generator=g) * 2.0 ** (c - 8)).to(torch.bfloat16) for c in range(N_CHIPS)]


def _indices(seed: int, rows: int = 32, k: int = 64) -> list:
    g = torch.Generator().manual_seed(seed)
    # uint32 range past float32's exact integers (2^24) and past int32
    return [
        torch.randint(0, 2**32, (1, 1, rows, k), generator=g, dtype=torch.int64).to(torch.uint32)
        for c in range(N_CHIPS)
    ]


CHUNKS = [PrefillChunk(0, 0, 1024), PrefillChunk(1, 1024, 1536)]


# ----------------------------------------------------------------------------------------------------------------
# E2: dump round trip
# ----------------------------------------------------------------------------------------------------------------


def test_boundary_round_trip_is_bit_exact(tmp_path):
    act = _activation(1)
    idx = _indices(2)
    other = _indices(3, rows=64, k=32)
    d = R.boundary_dir(tmp_path, 0, 18, 3)
    R.write_boundary(
        d,
        CHUNKS,
        host_mesh_tensor(act, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        [
            ("indexer_indices", host_mesh_tensor(idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)),
            ("kv_record", host_mesh_tensor(other, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)),
        ],
        MESH,
    )
    assert d == tmp_path / "pass_00" / "boundary_018" / "forward_0003"
    manifest = json.loads((d / R.CHUNKS_FILE).read_text())
    assert manifest["chunks"] == [[0, 0, 1024], [1, 1024, 1536]]
    assert manifest["mesh_shape"] == [4, 4]
    assert [t["name"] for t in manifest["tails"]] == ["indexer_indices", "kv_record"]
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [R.CHUNKS_FILE, R.ACTIVATION_FILE, "tail_0_indexer_indices.tensorbin", "tail_1_kv_record.tensorbin"]
    )

    got = R.read_boundary(d, expect_tails=["indexer_indices", "kv_record"])
    assert got.chunks == CHUNKS
    assert_same_bits(chips(got.activation), act)
    assert got.activation.layout == ttnn.TILE_LAYOUT and got.activation.dtype == ttnn.bfloat16
    assert [n for n, _ in got.tails] == ["indexer_indices", "kv_record"]
    assert_same_bits(chips(got.tails[0][1]), idx)
    assert_same_bits(chips(got.tails[1][1]), other)


def test_boundary_without_tails_and_refusals(tmp_path, expect_error):
    act = host_mesh_tensor(_activation(4), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    d = R.boundary_dir(tmp_path, 1, 9, 0)
    R.write_boundary(d, CHUNKS[:1], act, [], MESH)
    assert R.read_boundary(d, expect_tails=[]).tails == []
    with expect_error(FileExistsError, "exists"):  # a dump is never overwritten
        R.write_boundary(d, CHUNKS[:1], act, [], MESH)
    with expect_error(ValueError, "receiving stage takes"):
        R.read_boundary(d, expect_tails=["kv_record"])
    with expect_error(ValueError, "chip shards"):
        R.write_boundary(tmp_path / "x", CHUNKS, act, [], (2, 4))


def _fp8_bytes(t: ttnn.Tensor) -> torch.Tensor:
    """A single-chip fp8 host tensor's storage bytes, read through DLPack without any value conversion."""
    return torch.from_dlpack(t.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(torch.uint8)


def test_fp8_record_round_trip_keeps_every_byte(monkeypatch, tmp_path):
    """A scaled-FP8 KV record holding every fp8 byte pattern (subnormals, 0x7F and 0xFF included), different on every
    chip, is dumped and reloaded with every byte unchanged. (The read of the chips' bytes off the device, a mesh
    composer, is stood in for: the device test covers it.)"""
    g = torch.Generator().manual_seed(4)
    held = [torch.randperm(256, generator=g).to(torch.uint8).reshape(1, 1, 8, 32) for _ in range(N_CHIPS)]
    rec = ttnn.from_host_shards(R._fp8_from_chip_bytes(held), ttnn.MeshShape(*MESH))
    assert rec.dtype == ttnn.fp8_e4m3 and rec.layout == ttnn.ROW_MAJOR_LAYOUT
    monkeypatch.setattr(R, "_fp8_chip_bytes", lambda shards, mesh_shape, mesh_device: held)
    d = R.boundary_dir(tmp_path, 0, 36, 0)
    act = _activation(9)
    R.write_boundary(d, CHUNKS[:1], host_mesh_tensor(act, ttnn.bfloat16, ttnn.TILE_LAYOUT), [("kv_record", rec)], MESH)
    assert '"stored_as": "uint8 bytes"' in (d / R.CHUNKS_FILE).read_text()

    got = R.read_boundary(d, expect_tails=["kv_record"]).tails[0][1]
    assert got.dtype == ttnn.fp8_e4m3 and got.layout == ttnn.ROW_MAJOR_LAYOUT
    shards = R.per_chip_shards(got)
    assert len(shards) == N_CHIPS
    for c, (s, want) in enumerate(zip(shards, held)):
        assert torch.equal(_fp8_bytes(s).reshape(want.shape), want), f"chip {c}"


# ----------------------------------------------------------------------------------------------------------------
# The driver on a fake runtime
# ----------------------------------------------------------------------------------------------------------------

FAKE_LAYERS = 12
CHUNK = 64
WIDTH = 32
# global layer -> tails a cut just before it carries (outbound order)
FAKE_TAILS = {3: ["indexer_indices"], 6: ["indexer_indices", "kv_record"], 9: ["kv_record"]}


class FakeRuntime:
    """Per chip, a forward maps its packed rows h to h + layer-dependent terms + the slot's running KV sum (the
    attention to earlier chunks): equal results need every stage to see every earlier forward's KV. Tails are a
    deterministic function of the forward's activation, checked on receipt."""

    def __init__(self, stage: R.StageSpec):
        self.stage = stage
        self.inbound_tails = FAKE_TAILS.get(stage.first_layer, []) if not stage.is_first else []
        self.outbound_tails = FAKE_TAILS.get(stage.end, [])
        self.outbound_tail_tensors = []
        self.forwards = 0

    def make_forward_input(self, chunk_tokens, starts):
        rows = torch.tensor([t for chunk in chunk_tokens for t in chunk], dtype=torch.float32)
        per_chip = [(rows.reshape(-1, 1) * (c + 1)).expand(-1, WIDTH).reshape(1, 1, -1, WIDTH) for c in range(N_CHIPS)]
        return host_mesh_tensor([p.to(torch.bfloat16) for p in per_chip], ttnn.bfloat16, ttnn.TILE_LAYOUT)

    @staticmethod
    def tail_value(name, h):
        return [
            (x.float().sum().round().to(torch.int64).abs() + len(name))
            .reshape(1, 1, 1, 1)
            .expand(1, 1, 32, 8)
            .to(torch.uint32)
            .contiguous()
            for x in h
        ]

    def prefill_forward(self, x, kv, chunks, *, tails):
        received = chips(x)
        h = [t.float() for t in received]
        # the tails the sender computed from this same activation (its output), in this stage's inbound order
        assert len(tails) == len(self.inbound_tails)
        for name, t in zip(self.inbound_tails, tails):
            assert_same_bits(chips(t), self.tail_value(name, received))
        for layer in range(self.stage.first_layer, self.stage.end):
            for c in range(N_CHIPS):
                # every layer's output is bf16, as a device layer's: a cut anywhere sees the same values
                h[c] = (h[c] * 0.5 + (layer + 1) + kv["sums"].setdefault((layer, c), 0.0)).to(torch.bfloat16).float()
                kv["sums"][(layer, c)] += float(h[c].sum()) * 1e-3
        out = [v.to(torch.bfloat16) for v in h]
        self.outbound_tail_tensors = [
            host_mesh_tensor(self.tail_value(name, out), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            for name in self.outbound_tails
        ]
        self.forwards += 1
        return host_mesh_tensor(out, ttnn.bfloat16, ttnn.TILE_LAYOUT)


class FakeBuilder:
    mesh_device = None
    mesh_shape = MESH
    chunk_size = CHUNK

    def __init__(self):
        self.events = []
        self.live = 0
        self.runtimes = []  # weak references: a torn-down stage must be gone

    def build(self, stage):
        assert self.live == 0, "a stage was built while another is live"
        self.live += 1
        self.events.append(("build", stage.index))
        runtime = FakeRuntime(stage)
        self.runtimes.append(weakref.ref(runtime))
        return R.BuiltStage(stage, runtime, {"sums": {}})

    def release_forward_outputs(self, built, activation, tails):
        self.events.append(("release", built.spec.index, len(tails)))

    def teardown(self, built):
        self.live -= 1
        self.events.append(("teardown", built.spec.index, built.runtime.forwards))
        built.runtime = built.kv_caches = None  # as AdapterStageBuilder.teardown


FORWARDS = [
    [PrefillChunk(0, 0, CHUNK), PrefillChunk(1, 0, CHUNK)],
    [PrefillChunk(0, CHUNK, 2 * CHUNK - 10), PrefillChunk(1, CHUNK, CHUNK + 5)],
    [PrefillChunk(1, CHUNK + 5, 2 * CHUNK), PrefillChunk(0, 0, 0)],
]
TOKENS = {0: list(range(1, 2 * CHUNK + 1)), 1: list(range(500, 500 + 2 * CHUNK))}


def _final(tmp_path, counts, boundaries=None):
    stages, first = [], 0
    for i, n in enumerate(counts):
        stages.append(R.StageSpec(i, first, n))
        first += n
    builder = FakeBuilder()
    boundaries = R.DiskBoundaries(tmp_path) if boundaries is None else boundaries
    pipe = R.ReloadPipeline(builder, stages, boundaries, log=lambda _: None)
    pipe.run_pass(0, FORWARDS, TOKENS)
    return [pipe.final_hidden(0, f) for f in range(len(FORWARDS))], builder


def test_split_pass_equals_undivided_pass(tmp_path):
    whole, _ = _final(tmp_path / "whole", [FAKE_LAYERS])
    split, builder = _final(tmp_path / "split", [3, 3, 3, 3])
    for f, (a, b) in enumerate(zip(whole, split)):
        assert a.chunks == b.chunks == FORWARDS[f]
        assert_same_bits(chips(a.activation), chips(b.activation))
        assert a.tails == b.tails == []
    # stage-major: each stage runs every forward between its build and its teardown, one stage live at a time
    builds = [e for e in builder.events if e[0] in ("build", "teardown")]
    assert builds == [x for s in range(4) for x in (("build", s), ("teardown", s, len(FORWARDS)))]
    # every forward's outputs were released after the dump, with the stage's tails
    releases = [e for e in builder.events if e[0] == "release"]
    assert [(s, n) for _, s, n in releases] == [
        (s, len(FAKE_TAILS.get(3 * (s + 1), []))) for s in range(4) for _ in FORWARDS
    ]
    # the dumps of the cuts carry the tails in outbound order
    for b, names in FAKE_TAILS.items():
        m = json.loads((R.boundary_dir(tmp_path / "split", 0, b, 1) / R.CHUNKS_FILE).read_text())
        assert [t["name"] for t in m["tails"]] == names


def test_driver_keeps_no_reference_to_a_torn_down_stage(tmp_path):
    """The BuiltStage is the only holder of a stage's runtime: once the builder clears it, nothing the driver holds
    keeps the runtime (and so its device memory) alive - the DRAM view a teardown logs is the stage gone."""
    _, builder = _final(tmp_path, [3, 3, 3, 3])
    gc.collect()
    assert len(builder.runtimes) == 4 and all(r() is None for r in builder.runtimes)


def test_host_boundaries_give_the_disk_result(tmp_path, expect_error):
    """The in-memory hand-off (one process) and the dumps give the same final hidden state, tails included."""
    disk, _ = _final(tmp_path / "disk", [3, 3, 3, 3])
    held = R.HostBoundaries()
    host, _ = _final(None, [3, 3, 3, 3], held)
    for a, b in zip(disk, host):
        assert a.chunks == b.chunks
        assert_same_bits(chips(a.activation), chips(b.activation))
    for b, names in FAKE_TAILS.items():
        assert [n for n, _ in held.read((0, b, 1)).tails] == names
    with expect_error(ValueError, "receiving stage takes"):
        held.read((0, 3, 0), expect_tails=["kv_record"])
    with expect_error(FileExistsError, "exists"):
        held.write((0, 3, 0), FORWARDS[0], disk[0].activation, [], MESH)
    with expect_error(ValueError, "chip shards"):
        held.write((0, 99, 0), FORWARDS[0], disk[0].activation, [], (2, 4))


def test_stage_keeps_kv_over_the_pass(tmp_path):
    """A driver that rebuilt the stage per forward would lose the KV sums: the split result would differ from the
    whole. Checked by breaking it on purpose."""
    whole, _ = _final(tmp_path / "whole", [FAKE_LAYERS])

    class Forgetful(FakeBuilder):
        def build(self, stage):
            built = super().build(stage)
            real = built.runtime.prefill_forward

            def forget(x, kv_, chunks, *, tails):
                kv_["sums"].clear()
                return real(x, kv_, chunks, tails=tails)

            built.runtime.prefill_forward = forget
            return built

    stages = [R.StageSpec(0, 0, 6), R.StageSpec(1, 6, 6)]
    pipe = R.ReloadPipeline(Forgetful(), stages, R.DiskBoundaries(tmp_path / "forget"), log=lambda _: None)
    pipe.run_pass(0, FORWARDS, TOKENS)
    last = pipe.final_hidden(0, 2)
    assert not all(torch.equal(_bits(a), _bits(b)) for a, b in zip(chips(last.activation), chips(whole[2].activation)))


def test_driver_refuses_a_non_contiguous_plan(tmp_path, expect_error):
    with expect_error(ValueError, "contiguous"):
        R.ReloadPipeline(FakeBuilder(), [R.StageSpec(0, 0, 3), R.StageSpec(1, 4, 3)], R.DiskBoundaries(tmp_path))


def test_chunk_tokens_pad_to_the_chunk():
    got = R.chunk_tokens([PrefillChunk(0, 2, 5), PrefillChunk(0, 0, 0)], {0: [9, 8, 7, 6, 5, 4]}, 4)
    assert got == [[7, 6, 5, 0], [0, 0, 0, 0]]


# ----------------------------------------------------------------------------------------------------------------
# Mistral Large 4's plan
# ----------------------------------------------------------------------------------------------------------------


def test_ml4_plan_is_eight_nine_layer_stages_with_their_tails(monkeypatch):
    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    cfg = MistralLarge4Config
    plan = R.stage_plan(cfg.NUM_LAYERS, 8)  # the ML4 adapter sets no layer_split_boundaries
    assert [(s.first_layer, s.num_layers) for s in plan] == [(9 * i, 9) for i in range(8)]
    cuts = [s.first_layer for s in plan[1:]]
    indexer_types, sources = cfg.indexer_types(), cfg.kv_source_layers()
    # the top-k indices cross a cut whose next layer reuses them; the KV record a cut with a layer-35 consumer
    # at or after it and layer 35 before it (tt/mla/kv_sharing.boundary_kv_source)
    assert [b for b in cuts if indexer_types[b] == "shared"] == [18, 45, 54]
    assert [b for b in cuts if any(s < b <= l for l, s in enumerate(sources) if s != l)] == [36, 45, 54, 63]
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", "36,36")
    assert [(s.first_layer, s.num_layers) for s in R.stage_plan(cfg.NUM_LAYERS, 2)] == [(0, 36), (36, 36)]


# ----------------------------------------------------------------------------------------------------------------
# The host tail's row map
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sp_axis", [0, 1])
def test_hidden_rows_maps_positions_to_chips(sp_axis, expect_error):
    """Each chip's packed rows hold (chunk, global position) and its TP column slice; hidden_rows must return the
    requested positions' full rows."""
    chunk_size, hidden = 256, 4 * 8
    sp = tp = 4
    chunk_local = chunk_size // sp
    # chunk 0 aligned at 0, chunk 1 resumes mid-slab (a rotated chunk)
    chunks = [PrefillChunk(0, 0, 256), PrefillChunk(1, 3 * 64 + 16, 3 * 64 + 16 + 200)]
    from models.demos.common.prefill.chunk_layout import rotated_chunk_positions

    per_chip = [None] * N_CHIPS
    for s in range(sp):
        for t in range(tp):
            rows = []
            for k, c in enumerate(chunks):
                for p in rotated_chunk_positions(c.actual_start, sp, chunk_local)[s]:
                    rows.append([k * 10000 + p + t * 0.25 + j * 0.0 for j in range(hidden // tp)])
            coord = [0, 0]
            coord[sp_axis], coord[1 - sp_axis] = s, t
            per_chip[coord[0] * MESH[1] + coord[1]] = torch.tensor(rows, dtype=torch.float32).reshape(
                1, 1, -1, hidden // tp
            )
    act = host_mesh_tensor(per_chip, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
    want = [(0, 0), (0, 255), (1, 3 * 64 + 16), (1, 3 * 64 + 16 + 199), (1, 300)]
    got = R.hidden_rows(act, chunks, chunk_size, MESH, sp_axis, want)
    for (k, p), row in zip(want, got):
        expect = torch.cat([torch.full((hidden // tp,), k * 10000 + p + t * 0.25) for t in range(tp)])
        assert torch.equal(row, expect), (k, p)
    with expect_error(ValueError, "not a real token"):
        R.hidden_rows(act, chunks, chunk_size, MESH, sp_axis, [(1, 0)])
