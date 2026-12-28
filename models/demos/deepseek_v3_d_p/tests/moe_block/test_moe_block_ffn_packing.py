# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The model adapter (TtMoEBlockFfn) keeps a layer's prepared weights by their packing - host only, no device.

The chunk picks the block's plans, and the head's weights are packed for its plan's layout (GX x GY matmul cores, MT,
the K step KB): a layer whose calls change chunk must get weights packed for each block's plan, not the first block's.
The ops are replaced by fakes that record the layout each bundle was packed for, so one adapter run on two blocks is
compared with a fresh adapter for each. test_moe_block_models.test_moe_block_chunk_switch is the same check on a Galaxy,
on the block's outputs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk
from models.demos.deepseek_v3_d_p.tt.moe_block import moe_block_ffn as mbf

H, IS, E, LAT = 64, 32, 32, 48  # (small dims: the fakes only read them)


def _lay(GY=10, MT=2, KB=8, NCH=1, NIT=1, GX=11):
    return SimpleNamespace(
        engine_columns=GX,
        engine_rows=GY,
        row_tiles_per_core=MT,
        k_step_tiles=KB,
        row_chunks=NCH,
        router_iterations=NIT,
        compact_reduce_scatter_zones=False,
    )


FLAT = dict(
    nongated=False,
    down_k_first=[],
    down_k_tiles=0,
    dram_banks=8,
    gate_up_weight_slots=8,
    column_groups_per_weight_slot=2,
    gate_up_pairs_per_core=1,
    units_per_core=0,
    gate_up_k_blocks=4,
    down_core_count=10,
    down_columns_per_core=[2] * 10,
    down_first_columns=list(range(0, 20, 2)),
    down_weight_region_tiles=96,
    row_tiles_per_sub_block=4,
    # (each core's 8 positions in one bank, cores 8 and 9 stacked after cores 0 and 1)
    down_bank_patterns=[[d % 8] * 8 for d in range(10)],
    down_weight_region_bases=[d // 8 * 8 for d in range(10)],
    down_weight_regions_per_bank=16,
)


class _FakeOps:
    """The adapter's moe_block calls: the head's plan is the block's (resources.head_lay); each prepared part records
    the layout it was packed for."""

    RouterScoreFunc = SimpleNamespace(Sigmoid="Sigmoid", Softmax="Softmax")

    def __init__(self):
        self.heads, self.tails, self.routed, self.plans = [], 0, [], 0
        self.router_biases = []  # (the router bias each prepared head was given)

    def plan_moe_head(self, resources, dtypes, accumulators, l1_free=None):
        self.plans += 1
        return SimpleNamespace(
            ok=True, planned=[SimpleNamespace(layout=resources.head_lay, predicted_us=1.0)], reason="", note=""
        )

    def prepare_moe_head_weights(self, gate, up, down, latent_down, rw, rb, *, resources, dtypes, accumulators):
        lay = resources.head_lay
        packed = (
            "head",
            lay.engine_columns,
            lay.engine_rows,
            lay.row_tiles_per_core,
            lay.k_step_tiles,
            round(float(gate.sum()), 3),
        )
        self.heads.append(packed)
        self.router_biases.append(rb)
        return packed

    def prepare_moe_tail_weights(self, latent_up, latent_norm, *, resources, row_blocks=1):
        self.tails += 1
        return ("w_up", round(float(latent_up.sum()), 3))


@pytest.fixture
def ops(monkeypatch, _fake_dims):
    fake = _FakeOps()
    monkeypatch.setattr(mbf.ttnn.experimental, "moe_block", fake, raising=False)  # (the ops)
    monkeypatch.setattr(mbf, "moe_block_utils", fake)  # (the plans)
    monkeypatch.setattr(mbf.ttnn, "from_torch", lambda t, dtype=None: t)

    def routed(self, block, sources=None):  # (the flat_gather layout: the plan's packing fields)
        lay = self._routed_layout(block)
        packed = ("routed",) + tuple(str(lay[k]) for k in self._ROUTED_PACKING)
        fake.routed.append(packed)
        return packed, packed, packed

    monkeypatch.setattr(mbf.TtMoEBlockFfn, "_routed", routed)
    return fake


def _cfg(latent: bool, score: str = "Sigmoid"):
    dims = SimpleNamespace(
        num_experts=E,
        emb_dim=H,
        latent_dim=LAT if latent else None,
        routed_width=LAT if latent else H,
        routed_expert_hidden_dim=IS,
        router=SimpleNamespace(score_func=score),
    )
    return SimpleNamespace(__name__="fake", dims=dims)  # (no adapter: its dims are the fake's, _fake_dims)


@pytest.fixture
def _fake_dims(monkeypatch):
    """The fake config's dims as the block's (moe_impl.moe_block_dims reads a real config's fields)."""
    monkeypatch.setattr(mbf, "moe_block_dims", lambda cfg: (cfg.dims, "silu"))


def _sd(latent: bool):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    sd = {
        "gate_weights": {"weight": r(E, H), "e_score_correction_bias": r(E)},
        "shared_expert_weights": {"gate_proj": r(IS, H), "up_proj": r(IS, H), "down_proj": r(H, IS)},
        "routed_expert_weights": [None] * E,  # (not read: _routed is the fake's)
    }
    if latent:
        sd["latent_weights"] = {"down_proj": r(LAT, H), "up_proj": r(H, LAT), "norm": r(LAT)}
    return sd


def _block(head_lay, flat=None, accumulators=16, chunk_aligned=False):
    return SimpleNamespace(
        resources=SimpleNamespace(head_lay=head_lay),
        dtypes=SimpleNamespace(shared_weights="WeightDtype.Bf8"),
        accumulators=accumulators,
        row_blocks=1,
        plan=SimpleNamespace(flat_plan=SimpleNamespace(as_dict=lambda: dict(flat or FLAT))),
        chunk_aligned=chunk_aligned,
    )


def _ffn(latent: bool):
    mesh = SimpleNamespace(shape=(8, 4))
    return mbf.TtMoEBlockFfn(mesh, _cfg(latent), layer_idx=1, state_dict=_sd(latent))


def _ffn_scored(score: str, bias: bool):
    """An adapter of a model whose router scores with `score`, its state dict with or without a correction bias."""
    sd = _sd(False)
    if not bias:
        del sd["gate_weights"]["e_score_correction_bias"]
    return mbf.TtMoEBlockFfn(SimpleNamespace(shape=(8, 4)), _cfg(False, score), layer_idx=1, state_dict=sd), sd


def _same(a, b):
    return (a.head, a.gate_up, a.down, a.w_up) == (b.head, b.gate_up, b.down, b.w_up)


@pytest.mark.parametrize("latent", [False, True], ids=["glm", "k3-latent"])
def test_two_head_plans_one_adapter_vs_fresh(ops, latent):
    """Two blocks whose head plans pack differently (GY 10 MT 2 KB 8 / GY 5 MT 4 KB 12): one adapter called on A, B,
    A again gives each block the weights a fresh adapter makes for it."""
    a, b = _block(_lay(GY=10, MT=2, KB=8)), _block(_lay(GY=5, MT=4, KB=12))
    ffn = _ffn(latent)
    wa, wb, wa2 = ffn._weights(a), ffn._weights(b), ffn._weights(a)
    fa, fb = _ffn(latent)._weights(a), _ffn(latent)._weights(b)
    assert wb.head[2:5] == (5, 4, 12), f"block B got head weights packed for {wb.head[1:5]}"
    assert _same(wa, fa) and _same(wb, fb), "the shared adapter's weights differ from fresh adapters'"
    assert wa2 is wa, "block A's weights were not reused"
    assert ops.plans == 4, f"{ops.plans} head plans looked up: a block's later calls re-planned"  # (A, B; fa, fb)
    assert wb.gate_up is wa.gate_up, "the routed experts (same flat plan) were laid out again"
    if latent:
        assert wb.w_up is wa.w_up, "the tail's W' (chunk-independent) was prepared again"


@pytest.mark.parametrize("latent", [False, True], ids=["glm", "k3-latent"])
def test_same_packing_reused(ops, latent):
    """Full, prefix and single-chunk schedules with the same weight layout share one pack."""
    ffn = _ffn(latent)
    full = ffn._weights(_block(_lay(NCH=2, NIT=2), accumulators=16))
    prefix = ffn._weights(_block(_lay(NCH=1, NIT=1), chunk_aligned=True))
    single = ffn._weights(_block(_lay(NCH=1, NIT=1), accumulators=12))
    assert prefix.head is single.head is full.head
    assert prefix.gate_up is single.gate_up is full.gate_up
    assert len(ops.heads) == 1 and len(ops.routed) == 1


def test_routed_layout_change(ops):
    """A block whose flat plan lays the experts out differently (gate/up slots, or only the down cores' DRAM banks) gets
    its own routed weights; the head (same plan) is kept."""
    ffn = _ffn(True)
    w1 = ffn._weights(_block(_lay()))
    w2 = ffn._weights(_block(_lay(), flat={**FLAT, "column_groups_per_weight_slot": 4, "gate_up_weight_slots": 4}))
    w3 = ffn._weights(_block(_lay(), flat={**FLAT, "row_tiles_per_sub_block": 2}))  # (not a packing field)
    # (only the down cores' banks differ - another chip's harvesting: core 9 split over banks 1 and 2)
    split = FLAT["down_bank_patterns"][:9] + [[1] * 4 + [2] * 4]
    w4 = ffn._weights(_block(_lay(), flat={**FLAT, "down_bank_patterns": split}))
    assert w2.gate_up is not w1.gate_up and w2.head is w1.head and w2.w_up is w1.w_up
    assert w3 is w1
    assert w4.gate_up is not w1.gate_up and w4.head is w1.head, "a new down bank layout reused the old routed weights"
    assert len(ops.routed) == 3 and len(ops.heads) == 1 and ops.tails == 1
    for change in ({"nongated": True}, {"down_k_first": [0] * 10}, {"down_k_tiles": 14}):
        assert ffn._routed_key(FLAT) != ffn._routed_key({**FLAT, **change})


def test_router_bias_given_is_passed_on(ops):
    """A model with a score correction bias: the head gets it as it is."""
    ffn, sd = _ffn_scored("Sigmoid", bias=True)
    ffn._weights(_block(_lay()))
    assert torch.equal(ops.router_biases[0], sd["gate_weights"]["e_score_correction_bias"])


@pytest.mark.parametrize("score", ["Sigmoid", "Softmax"])
def test_router_without_bias_gets_zeros(ops, score):
    """A router without a correction bias (Mistral Large 4's softmax router): the head gets a zero bias an expert."""
    ffn, _ = _ffn_scored(score, bias=False)
    ffn._weights(_block(_lay()))
    (bias,) = ops.router_biases
    assert bias.shape == (E,) and bias.dtype == torch.float32 and not bias.any()


def test_softmax_router_refuses_a_bias(ops, expect_error):
    """A softmax router's scores take no bias (it would move the selection but not the weights): refused, not applied."""
    ffn, _ = _ffn_scored("Softmax", bias=True)
    with expect_error(AssertionError, "softmax router takes no score correction bias"):
        ffn._weights(_block(_lay()))
    assert not ops.heads


def test_latent_weights_independent_of_row_chunks(ops):
    """The shared pack depends on the planned grid, MT and KB. Row chunks only change its traversal."""
    ffn = _ffn(True)
    single = ffn._weights(_block(_lay(NCH=1)))
    mixed = ffn._weights(_block(_lay(NCH=2)))
    more = ffn._weights(_block(_lay(NCH=4)))
    assert single.head is mixed.head
    assert more.head is mixed.head
    assert single.gate_up is mixed.gate_up
    assert single.w_up is mixed.w_up
    assert len(ops.heads) == 1 and len(ops.routed) == 1 and ops.tails == 1


def test_program_cache_separates_models_but_shares_layers(monkeypatch):
    from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload
    from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MODELS

    mesh = SimpleNamespace(shape=(4, 4))
    released = []

    def fake_block(mesh, resources, **options):
        spec = SimpleNamespace(memory_config=SimpleNamespace(shard_spec=SimpleNamespace(shape=(1,))))
        return SimpleNamespace(arena_spec=spec, expert_kw=options, accumulators=16)

    monkeypatch.setattr(mbf, "MoEBlock", fake_block)
    monkeypatch.setattr(
        mbf.moe_block_utils,
        "MoEBlockResources",
        lambda *args: SimpleNamespace(release=lambda: released.append(True)),
    )
    monkeypatch.setattr(mbf.moe_block_utils, "plan_moe_head", lambda *args: SimpleNamespace(ok=False))

    def layers(name):
        return [mbf.TtMoEBlockFfn(mesh, MODELS[name].cfg, i) for i in (0, 1)]

    # Both use the same fabric packet size. Their expert layouts still need distinct programs.
    names = ("kimi_k3_1", "mistral_5_flash")
    monkeypatch.delenv("MOE_BLOCK_SPLIT_ROWS", raising=False)
    assert {model_fabric_payload(name) for name in names} == {7232}
    pairs = [layers(name) for name in names]
    try:
        for width in (1, 4):
            args = (width * 2560, width)
            blocks = [first._block(*args) for first, _ in pairs]
            assert blocks[0] is not blocks[1]
            assert [block.expert_kw["layout"].split_down_k for block in blocks] == [False, True]
            for block, (first, second) in zip(blocks, pairs, strict=True):
                assert second._block(*args) is block
    finally:
        mbf.release_blocks(mesh)
    assert len(released) == 4


class _Checkpoint:
    """An adapter whose checkpoint holds `sd`'s router, shared expert and latent pair; counts the reads."""

    def __init__(self, sd):
        self.sd, self.reads = sd, 0

    def moe_block_nonrouted_weights(self, layer_idx, hf_config=None):
        self.reads += 1
        g, s, lat = self.sd["gate_weights"], self.sd["shared_expert_weights"], self.sd.get("latent_weights")
        w = dict(router_weight=g["weight"], router_bias=g["e_score_correction_bias"])
        w.update(gate=s["gate_proj"], up=s["up_proj"], down=s["down_proj"])
        if lat is not None:
            w.update(latent_down=lat["down_proj"], latent_up=lat["up_proj"], latent_norm=lat["norm"])
        return w


PERM = torch.arange(E).flip(0)  # (stands in for the cached experts' order, block_order_perm)
GIVEN = {"none": (), "router": ("gate_weights",), "all": ("gate_weights", "shared_expert_weights", "latent_weights")}


@pytest.mark.parametrize("latent", [False, True], ids=["glm", "k3-latent"])
@pytest.mark.parametrize("given", GIVEN)
@pytest.mark.parametrize("experts", [False, True], ids=["no_experts", "experts"])
@pytest.mark.parametrize("cached", [False, True], ids=["no_cache", "cache"])
def test_which_weights_are_used(ops, monkeypatch, tmp_path, cached, experts, given, latent):
    """TtMoEBlockFfn's table: the experts from the cache whenever there is one (cache_path, else the adapter's default),
    the rest from the state dict where it has it and from the checkpoint where it does not; the router's rows in the
    experts' order. The state dict and the checkpoint hold different weights."""
    sd = _sd(latent)
    checkpoint = {k: v if k == "routed_expert_weights" else {n: t + 1 for n, t in v.items()} for k, v in sd.items()}
    adapter = _Checkpoint(checkpoint)
    monkeypatch.setattr(mbf, "model_adapter", lambda cfg: adapter)
    monkeypatch.setattr(mbf, "block_order_perm", lambda mesh, epc, sp_axis=0: PERM)
    written, used, made = [], [], {}
    monkeypatch.setattr(mbf.RoutedExpertCache, "write_missing", lambda self, w: written.append(w) or 0)
    fake_routed = mbf.TtMoEBlockFfn._routed
    monkeypatch.setattr(
        mbf.TtMoEBlockFfn,
        "_routed",
        lambda self, block, sources=None: used.append(sources) or fake_routed(self, block, sources),
    )
    nonrouted = mbf.TtMoEBlockFfn._nonrouted_weights
    monkeypatch.setattr(
        mbf.TtMoEBlockFfn, "_nonrouted_weights", lambda self: made.update(nonrouted(self)) or dict(made)
    )

    state = {k: sd[k] for k in GIVEN[given] if k in sd}
    if experts:
        state["routed_expert_weights"] = sd["routed_expert_weights"]
    ffn = mbf.TtMoEBlockFfn(
        SimpleNamespace(shape=(8, 4)),
        _cfg(latent),
        layer_idx=3,
        cache_path=tmp_path if cached else None,
        state_dict=state or None,
    )
    assert "routed_expert_weights" not in ffn.host_sd
    assert (ffn._host_experts is not None) == (experts and not cached), "the experts stay on the host next to a cache"
    assert len(written) == (experts and cached)
    ffn._weights(_block(_lay()))
    from_host = experts and not cached
    assert (used[0] is not None) == from_host

    order = slice(None) if from_host else PERM
    router = (sd if given != "none" else checkpoint)["gate_weights"]
    assert torch.equal(made["router_weight"], router["weight"][order])
    assert torch.equal(made["router_bias"], router["e_score_correction_bias"][order])
    rest = sd if given == "all" else checkpoint
    assert torch.equal(made["gate"], rest["shared_expert_weights"]["gate_proj"])
    assert torch.equal(made["down"], rest["shared_expert_weights"]["down_proj"])
    if latent:
        assert torch.equal(made["latent_up"], rest["latent_weights"]["up_proj"])
    assert adapter.reads == (given != "all"), "the checkpoint was read for weights the state dict has"


def test_state_dict_and_cache_need_no_adapter(ops, monkeypatch, tmp_path):
    """A full state dict with a cache (synthetic weights, a config no adapter names) reads no checkpoint."""
    monkeypatch.setattr(mbf, "block_order_perm", lambda mesh, epc, sp_axis=0: PERM)
    monkeypatch.setattr(mbf.RoutedExpertCache, "write_missing", lambda self, w: 0)
    ffn = mbf.TtMoEBlockFfn(
        SimpleNamespace(shape=(8, 4)), _cfg(True), layer_idx=3, cache_path=tmp_path, state_dict=_sd(True)
    )
    assert ffn.adapter is None and ffn._weights(_block(_lay())).head is not None


@pytest.fixture
def files(monkeypatch):
    """ttnn's cache file I/O on torch files: as_tensor appends the dtype and layout to the name, load_tensor takes the
    full name. Returns the names loaded."""
    from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping

    loaded = []

    def as_tensor(t, *, mesh_mapper, layout, dtype, cache_file_name, cache_dump_mode):
        torch.save(t.clone(), f"{cache_file_name}_dtype_{dtype.name}_layout_{layout.name}.tensorbin")

    def load_tensor(path, *, device):
        loaded.append(Path(path).name)
        memory = SimpleNamespace(buffer_type=mbf.ttnn.BufferType.DRAM, is_sharded=lambda: False)
        return SimpleNamespace(value=torch.load(path), memory_config=lambda: memory)

    monkeypatch.setattr(mbf.ttnn, "as_tensor", as_tensor)
    monkeypatch.setattr(mbf.ttnn, "load_tensor", load_tensor)
    monkeypatch.setattr(ExpertMapping, "get_weights_mesh_mapper", staticmethod(lambda mesh: None))
    return loaded


def _experts(n=E):
    """Every expert's projections filled with its own number: expert e's gate e, up e + 0.25, down e + 0.5."""
    full = lambda v, *s: torch.full(s, float(v))  # noqa: E731
    return [
        {"gate_proj": full(e, IS, H), "up_proj": full(e + 0.25, IS, H), "down_proj": full(e + 0.5, H, IS)}
        for e in range(n)
    ]


@pytest.mark.parametrize("dtype", [mbf.ttnn.bfloat4_b, mbf.ttnn.bfloat8_b], ids=["bf4", "bf8"])
@pytest.mark.parametrize("override, number", [(None, 5), (0, 0)], ids=["layer_idx", "override_0"])
def test_expert_files_are_read_under_the_name_they_are_written(ops, files, tmp_path, override, number, dtype):
    """Layer 5's files are layer_5's by default (GLM-5.3, Kimi-K3) and layer_0's with the override (MiniMax-M3's folder a
    layer), written and read alike; a partial set gets only its missing files."""
    ffn = mbf.TtMoEBlockFfn(
        SimpleNamespace(shape=(4, 4)),
        _cfg(False),
        layer_idx=5,
        cache_path=tmp_path,
        cache_layer_idx_override=override,
        options=mbf.MoEBlockFfnOptions(routed_weights_dtype=dtype),
    )
    assert ffn.layer_idx == 5, "the override moved the layer the router and shared expert are read from"
    cache = ffn.expert_cache
    assert cache.write_missing(_experts()) == 6  # (32 experts on 16 chips: 2 a chip, 3 projections)
    names = [
        f"layer_{number}.routed_expert.local_{le}_{proj}_dtype_{dtype.name}_layout_TILE.tensorbin"
        for le in range(2)
        for proj in ("gate", "up", "down")
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names)

    first = [t.value for t in cache.load()]
    assert files == names
    for s, t in enumerate(first):  # (each chip has its own expert, transposed to [in, out])
        assert t.shape == ((4, 4, IS, H) if s % 3 == 2 else (4, 4, H, IS))
        assert len({float(x) for x in t[:, :, 0, 0].flatten()}) == 16
        assert all(float(x) % 1 == (0, 0.25, 0.5)[s % 3] for x in t[:, :, 0, 0].flatten())

    assert cache.missing() == [] and cache.write_missing(_experts()) == 0
    (tmp_path / names[4]).unlink()
    kept = {n: (tmp_path / n).stat().st_mtime_ns for n in names if n != names[4]}
    assert cache.missing() == [(1, "up")] and cache.write_missing(_experts()) == 1
    assert {n: (tmp_path / n).stat().st_mtime_ns for n in kept} == kept
    assert all(torch.equal(a, b.value) for a, b in zip(first, cache.load()))


def test_missing_expert_file_is_an_error(ops, files, tmp_path, expect_error):
    """A file of another layer number or precision does not stand in, and nothing is written in its place."""
    mesh = SimpleNamespace(shape=(4, 4))
    mbf.RoutedExpertCache(mesh, tmp_path, 5, E).write_missing(_experts())
    before = sorted(p.name for p in tmp_path.iterdir())
    for cache in (
        mbf.RoutedExpertCache(mesh, tmp_path, 0, E),
        mbf.RoutedExpertCache(mesh, tmp_path, 5, E, dtype=mbf.ttnn.bfloat8_b),
    ):
        with expect_error(AssertionError, "no layer_"):
            cache.load()
    assert sorted(p.name for p in tmp_path.iterdir()) == before and not files


def test_reject_conflicting_expert_caches(tmp_path, expect_error):
    with expect_error(ValueError, "cache_path or host_source_cache"):
        mbf.TtMoEBlockFfn(None, _cfg(True), 0, cache_path=tmp_path, host_source_cache=tmp_path / "projected")


def test_reject_oversized_pack_before_device_setup(expect_error):
    ffn = object.__new__(mbf.TtMoEBlockFfn)
    with expect_error(ValueError, "1..8 chunks"):
        ffn._block(9 * 2560, forward_chunks=9)


@pytest.mark.parametrize("rows, aligned", [(640, True), (480, False)])
@pytest.mark.parametrize("record", [PrefillChunk, lambda *args: args], ids=["chunk", "tuple"])
def test_compact_input_must_cover_host_chunks(rows, aligned, record, monkeypatch, expect_error, _fake_dims):
    ffn = _ffn(False)
    block = object.__new__(mbf.MoEBlock)
    block.resources = SimpleNamespace(config=SimpleNamespace(forward_chunks=4))
    block.chunk_aligned, block.chunks_per_split, block.split_rows = aligned, 4, 4 * rows
    monkeypatch.setattr(ffn, "_block", lambda *args: block)
    monkeypatch.setattr(ffn, "_weights", lambda block: None)
    monkeypatch.setattr(mbf, "pad_activation", lambda x, rows, consume: x)
    x = SimpleNamespace(shape=(1, 1, rows, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    chunks = [record(i, 0, rows * 8) for i in range(3)] + [record(0, 0, 0)]
    with expect_error(ValueError, "active prefix must cover every live chunk"):
        ffn(x, chunks=chunks, active_chunks=1, residual_chunks=1)


def test_reject_conflicting_packed_metadata(expect_error, _fake_dims):
    ffn = _ffn(False)
    with expect_error(ValueError, "either chunks or forward_metadata"):
        ffn(None, chunks=[(0, 0, 2560)], forward_metadata=object())


def _socket_record(width, **override):
    record = dict(
        storage_type=lambda: ttnn.DEVICE_STORAGE_TYPE,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        shape=(1, 1, 1, 3 if width == 1 else 14),
        memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG,
    )
    return SimpleNamespace(**dict(record, **override))


@pytest.mark.parametrize("build", ["kimi_k3_1", "mistral_5_flash"])
@pytest.mark.parametrize(
    "chunks",
    [
        [PrefillChunk(12, 2560, 2561)],
        [PrefillChunk(15, 1047040, 1048512)],
        [PrefillChunk(1, 0, 2560), PrefillChunk(1, 2560, 2561), EMPTY_CHUNK, EMPTY_CHUNK],
        [PrefillChunk(0, 0, 31), PrefillChunk(1, 0, 2560), PrefillChunk(2, 0, 33), PrefillChunk(3, 0, 639)],
        [PrefillChunk(0, 2560 * n, 2560 * (n + 1)) for n in range(4)],
    ],
)
def test_moe_consumes_the_exact_socket_record(build, chunks, expect_error):
    from models.demos.common.prefill.prefill_chunk import forward_metadata_words
    from models.demos.deepseek_v3_d_p.tests.prefill_cases import get_case
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words

    width = len(chunks)
    words = [word & 0xFFFFFFFF for word in forward_metadata_words(chunks, width)]
    assert words == forward_words(chunks, width)
    record = _socket_record(width)
    assert len(words) == record.shape[-1]
    pack, error = get_case(build).packing_case()
    assert pack(chunks, record) == dict(forward_chunks=width, forward_metadata=record)
    assert pack(chunks) == dict(forward_chunks=width, chunks=chunks)
    if error:
        for incompatible in (
            _socket_record(width, storage_type=lambda: None),
            _socket_record(width, shape=(1, 1, 1, 1)),
            _socket_record(width, dtype=ttnn.bfloat16),
            _socket_record(width, layout=ttnn.TILE_LAYOUT),
            _socket_record(width, memory_config=lambda: ttnn.L1_MEMORY_CONFIG),
        ):
            with expect_error(ValueError, error):
                pack(chunks, incompatible)
