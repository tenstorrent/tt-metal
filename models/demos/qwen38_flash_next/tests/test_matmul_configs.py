# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/matmul_configs.py: the serving-decode shapes, the config builders, check() and the cases
the decode matmul sweep runs. No device."""

import dataclasses
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc
from models.demos.blackhole.qwen36.tt.attention.tp import TPAttention
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet
from models.demos.qwen38_flash_next.tt import matmul_configs as mc
from models.demos.qwen38_flash_next.tt.decoder_layer import projection_decode_configs
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.slot_attention import Qwen38SlotAttention, _FullHeads

BLACKHOLE_GRID = ttnn.CoreCoord(11, 10)  # Blackhole worker grid (qwen36 tp_common: 11 columns on P150)
GATE = mc.DECODE_MATMULS["routed_gate"]
DOWN = mc.DECODE_MATMULS["routed_down"]
HC_UP = mc.DECODE_MATMULS["hc_up"]


def test_serving_decode_shapes_and_bytes():
    """Per-chip shapes and weight bytes: 27.9 MB of bf8_b for each routed projection, i.e. 54 us at 512 GB/s."""
    assert GATE.tiles == (1, 80, 320)
    assert DOWN.tiles == (1, 20, 80) and DOWN.batch == 16
    assert HC_UP.tiles == (1, 10, 320)
    assert GATE.weight_bytes == DOWN.weight_bytes == 80 * 320 * 1088
    assert HC_UP.weight_bytes == 10 * 320 * 2048
    assert GATE.floor_us() == pytest.approx(54.4, abs=0.1)


@pytest.mark.parametrize("name", ["routed_gate", "routed_down"])
def test_m8_routed_matmuls_sweep_the_m32_variants(name):
    """m = 8 (1 token per row) pads to the one tile row of m = 32: same tiles, bytes and candidate configs. Only the
    m = 32 entry is a model call (production_variants)."""
    m32, m8 = mc.DECODE_MATMULS[name], mc.DECODE_MATMULS[f"{name}_m8"]
    assert m8.m == 8 and m8.tiles == m32.tiles and m8.weight_bytes == m32.weight_bytes and m8.batch == m32.batch
    production = {v.name for v in mc.production_variants(m32, BLACKHOLE_GRID)}
    assert [v.name for v in mc.sweep_variants(m8, BLACKHOLE_GRID)] == [
        v.name for v in mc.sweep_variants(m32, BLACKHOLE_GRID) if v.name not in production
    ]
    assert mc.production_variants(m8, BLACKHOLE_GRID) == []


@pytest.mark.parametrize("name", list(mc.DECODE_MATMULS))
def test_every_sweep_variant_passes_the_host_checks(name):
    mm = mc.DECODE_MATMULS[name]
    variants = mc.sweep_variants(mm, BLACKHOLE_GRID)
    assert variants[0] == mc.Variant("default") and len(variants) > 1
    names = [v.name for v in variants]
    assert len(names) == len(set(names)) and all(n.replace("_", "").isalnum() for n in names)
    for v in variants[1:]:
        if v.config is not None:  # DEFAULT_PRODUCTION_VARIANT: the default program at the model's placement
            assert mc.check(mm, v.config, BLACKHOLE_GRID, fp32_acc=v.fp32_acc) == [], v.name


def test_1d_config_covers_the_output_with_one_tile_row():
    config = mc.mcast_1d_config(GATE, (11, 4), 20)
    assert config.per_core_M == 1 and config.per_core_N == 8  # ceil(320 / 44)
    assert (config.out_subblock_h, config.out_subblock_w) == (1, 4)  # fp32 dest: at most 4 tiles
    assert config.fuse_batch and config.mcast_in0
    assert mc.mcast_1d_config(GATE, (11, 4), 20, fp32_acc=False).out_subblock_w == 8
    assert not mc.mcast_1d_config(DOWN, (10, 1), 20).fuse_batch  # one weight per expert


def test_hc_up_variants_fuse_the_sigmoid():
    config = mc.mcast_1d_config(HC_UP, (10, 8), 10)
    assert config.fused_activation is not None
    assert mc.mcast_1d_config(GATE, (10, 8), 10).fused_activation is None


def test_down_variants():
    """2D: one grid row (one tile row leaves the other rows idle). 1D: the full grid with one output tile per core and
    the widest K block, the case with the fewest steps."""
    variants = [v for v in mc.sweep_variants(DOWN, BLACKHOLE_GRID)[1:] if v.config is not None]
    for v in variants:
        grid = v.config.compute_with_storage_grid_size
        if isinstance(v.config, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig):
            assert grid.y == 1 and v.config.per_core_N * grid.x == 80
        else:
            assert not v.config.fuse_batch
    assert "1d_g11x10_k20" in {v.name for v in variants}


@pytest.mark.parametrize(
    "config, fp32_acc, problem",
    [
        (mc.mcast_1d_config(GATE, (11, 4), 20), True, None),
        (mc.mcast_1d_config(GATE, (11, 4), 30), True, "does not divide kt"),
        (mc.mcast_1d_config(GATE, (12, 4), 20), True, "exceeds the device grid"),
        (mc.mcast_1d_config(GATE, (11, 4), 20, fp32_acc=False), True, "dest tiles"),
        (mc.mcast_1d_config(GATE, (10, 2), 80), True, "estimated L1"),
    ],
    ids=["fits", "k_block", "grid", "subblock", "l1"],
)
def test_check_names_each_problem(config, fp32_acc, problem):
    problems = mc.check(GATE, config, BLACKHOLE_GRID, fp32_acc=fp32_acc)
    if problem is None:
        assert problems == []
    else:
        assert any(problem in p for p in problems), problems


def test_a_smaller_device_grid_drops_the_large_grids():
    small = ttnn.CoreCoord(8, 8)
    for v in mc.sweep_variants(GATE, small)[1:]:  # routed_gate: no production variants (not in DECODE_CONFIGS)
        grid = v.config.compute_with_storage_grid_size
        assert grid.x <= 8 and grid.y <= 8


def test_a_wider_device_grid_adds_its_full_grid():
    wide = ttnn.CoreCoord(12, 10)
    grids = {
        (v.config.compute_with_storage_grid_size.x, v.config.compute_with_storage_grid_size.y)
        for v in mc.sweep_variants(GATE, wide)[1:]
    }
    assert (12, 10) in grids and (11, 10) in grids


GALAXY_GRID = ttnn.CoreCoord(12, 10)  # compute_with_storage_grid_size() on the Galaxy with fabric on


def _grid(config):
    return config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y


@pytest.mark.parametrize("name", sorted(mc.DECODE_CONFIGS))
@pytest.mark.parametrize("m", [8, 32], ids=["decode1", "decode4"])
def test_decode_takes_the_tuned_config(name, m):
    """Decode (one tile row): every DECODE_CONFIGS entry builds its 1D config at the call shape and passes check()
    on the Galaxy grid, and on a single chip's 11 x 10 grid when its grid fits there."""
    mm = mc.DECODE_MATMULS[name]
    grid, in0_block_w = mc.DECODE_CONFIGS[name]
    # The 12-column grids of the GDN / attention projections need the Galaxy's grid (test_12_column_configs_...).
    device_grids = [g for g in (GALAXY_GRID, BLACKHOLE_GRID) if grid[0] <= g.x and grid[1] <= g.y]
    assert GALAXY_GRID in device_grids
    for device_grid in device_grids:
        config = mc.decode_program_config(name, m, mm.k, mm.n, mm.weight_dtype, device_grid, batch=mm.batch)
        assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
        assert _grid(config) == grid and config.in0_block_w == in0_block_w and config.per_core_M == 1
        assert config.fuse_batch == (mm.batch == 1)


@pytest.mark.parametrize("name", sorted(mc.DECODE_CONFIGS))
def test_prefill_and_small_grids_keep_the_callers_program(name):
    mm = mc.DECODE_MATMULS[name]
    assert mc.decode_program_config(name, 64, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID, batch=mm.batch) is None
    assert mc.decode_program_config(name, 32, mm.k, mm.n, mm.weight_dtype, ttnn.CoreCoord(4, 1), batch=mm.batch) is None


def test_routed_down_config_is_the_measured_one():
    """40 cores x 2 output tiles of H, K in steps of 10 tiles, one weight per expert (no batch fold)."""
    config = mc.decode_program_config("routed_down", 32, 640, 2560, ttnn.bfloat8_b, GALAXY_GRID, batch=16)
    assert _grid(config) == (8, 5) and config.per_core_N == 2 and config.in0_block_w == 10 and not config.fuse_batch


def test_routed_gate_up_keeps_the_default_program():
    """The default program beat every swept config for the routed gate / up projection."""
    assert "routed_gate" not in mc.DECODE_CONFIGS


# ------------------------------------------------------------------ the model's call in the sweep (output dtype, L1)
def test_router_sweeps_with_the_models_fp32_output():
    """tt/moe.py route() asks the router linear for fp32 logits: every router variant runs with that dtype, and the
    L1 estimate counts the fp32 output block."""
    router = mc.DECODE_MATMULS["router"]
    fp32_outputs = ("router", "lm_head")  # tt/model.py: the LM head's logits are fp32 too
    assert all(mc.DECODE_MATMULS[name].output_dtype == ttnn.float32 for name in fp32_outputs)
    assert all(mm.output_dtype == ttnn.bfloat16 for name, mm in mc.DECODE_MATMULS.items() if name not in fp32_outputs)
    config = mc.mcast_1d_config(router, (8, 4), 20)
    as_bf16 = mc.l1_estimate(config, router.weight_dtype, out_dtype=ttnn.bfloat16)
    as_fp32 = mc.l1_estimate(config, router.weight_dtype, out_dtype=ttnn.float32)
    assert as_fp32 - as_bf16 == config.per_core_M * config.per_core_N * (mc.TILE_BYTES[ttnn.float32] - 2048)


@pytest.mark.parametrize("name", sorted(mc.DECODE_CONFIGS))
def test_every_decode_config_matmul_sweeps_the_models_call(name):
    """The last variants are the model's call: the selected config at the call's placement, after the default program
    at that placement when it is L1 (the routed down projection: QWEN38_MOE_DECODE_L1)."""
    mm = mc.DECODE_MATMULS[name]
    variants = mc.sweep_variants(mm, GALAXY_GRID)
    selected = variants[-1]
    expected = mc.decode_program_config(name, mm.m, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID, batch=mm.batch)
    assert selected.name == mc.SELECTED_VARIANT and str(selected.config) == str(expected)  # configs have no ==
    assert selected.in_l1 == selected.out_l1 == mm.production_l1
    default_production = [v for v in variants if v.name == mc.DEFAULT_PRODUCTION_VARIANT]
    if mm.production_l1:
        assert default_production == [mc.Variant(mc.DEFAULT_PRODUCTION_VARIANT, in_l1=True, out_l1=True)]
    else:
        assert default_production == []


def test_routed_down_is_the_only_l1_call():
    # routed_down and its bfloat4_b cases: the same call on another weight format
    assert [name for name, mm in mc.DECODE_MATMULS.items() if mm.production_l1] == [
        "routed_down",
        "routed_down_bfp4",
        "routed_down_bfp4_lofi",
    ]


def test_bfp4_weights_take_their_own_entry_else_the_bf8_one(monkeypatch):
    """config_key: bfloat4_b weights look up `<name>_bfp4` when it exists; decode_program_config takes that entry,
    falls back to the bf8 entry when the bfp4 one has no config, and gives None (the default program) when neither
    has."""
    assert mc.config_key("routed_down", ttnn.bfloat4_b) == "routed_down_bfp4"
    assert mc.config_key("routed_down", ttnn.bfloat8_b) == "routed_down"
    assert mc.config_key("router", ttnn.bfloat4_b) == "router"  # no bfp4 entry
    grid = ttnn.CoreCoord(12, 10)

    def down(dtype):
        return mc.decode_program_config("routed_down", 32, 640, 2560, dtype, grid, batch=16)

    def gate(dtype):
        return mc.decode_program_config("routed_gate", 32, 2560, 16 * 640, dtype, grid)

    assert down(ttnn.bfloat4_b).compute_with_storage_grid_size.x == mc.DECODE_CONFIGS["routed_down_bfp4"][0][0]
    assert down(ttnn.bfloat8_b).compute_with_storage_grid_size.x == mc.DECODE_CONFIGS["routed_down"][0][0]
    assert gate(ttnn.bfloat4_b).compute_with_storage_grid_size.x == mc.DECODE_CONFIGS["routed_gate_bfp4"][0][0]
    assert gate(ttnn.bfloat8_b) is None  # bf8 gate / up: the default program
    monkeypatch.delitem(mc.DECODE_CONFIGS, "routed_down_bfp4")
    monkeypatch.delitem(mc.DECODE_CONFIGS, "routed_gate_bfp4")
    assert str(down(ttnn.bfloat4_b)) == str(down(ttnn.bfloat8_b))  # no bfp4 entry: the bf8 one
    assert gate(ttnn.bfloat4_b) is None


# ----------------------------------------------------------------------------- layouts and the selection report
@pytest.mark.parametrize(
    "enabled, slot_users, expected",
    [(True, 4, True), (True, None, False), (False, 4, False), (False, None, False)],
    ids=["slot-on", "row-on", "slot-off", "row-off"],
)
def test_decode_configs_only_in_the_slot_layout(enabled, slot_users, expected):
    """The one-user-per-row layout (slot_users None) keeps the default programs whatever the switch says."""
    assert mc.decode_configs_in_layout(enabled, slot_users) is expected


def test_decoder_layer_guards_the_moe_and_indexer_configs():
    """with_layout_decode_configs, applied by the decoder layer to its MoEConfig and IndexerConfig, turns the switch
    off in the one-user-per-row layout and leaves it as given in the one-user-per-chip layout."""
    from models.demos.qwen38_flash_next.tt.decoder_layer import with_layout_decode_configs
    from models.demos.qwen38_flash_next.tt.moe import MoEConfig

    moe = MoEConfig(
        hidden=2560,
        n_experts=512,
        top_k=10,
        inter=640,
        shared_inter=640,
        norm_topk_prob=True,
        decode_matmul_configs=True,
    )
    assert with_layout_decode_configs(moe, 4).decode_matmul_configs
    assert not with_layout_decode_configs(moe, None).decode_matmul_configs
    off = dataclasses.replace(moe, decode_matmul_configs=False)
    assert not with_layout_decode_configs(off, 4).decode_matmul_configs
    assert with_layout_decode_configs(moe, None) == dataclasses.replace(moe, decode_matmul_configs=False)


def test_selected_configs_are_reported_per_call_shape(monkeypatch):
    monkeypatch.setattr(mc, "_SELECTED", {})  # this test's calls only (the first answer per shape is kept)
    mm = mc.DECODE_MATMULS["routed_down"]
    config = mc.decode_program_config("routed_down", 32, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID, batch=16)
    assert mc.decode_program_config("routed_down", 64, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID, batch=16) is None
    selected = mc.selected_decode_configs()
    assert selected["routed_down [16] 32x640x2560"] == mc.describe_config(config) == "1D 8x5 in0_block_w 10"
    assert not any(" 64x" in key for key in selected), "prefill shapes are not decode selections"
    mc.decode_program_config("router", 32, 2560, 512, ttnn.bfloat16, ttnn.CoreCoord(4, 1))
    assert mc.selected_decode_configs()["router [1] 32x2560x512"].startswith("default program (grid 8x4 exceeds")


# ------------------------------------------------------------- the GDN and one-user-per-chip attention projections
# The core budgets of the 2026-11-15 Galaxy sweep, from which qwen36 tp_common.create_matmul_1d_decode_progcfg shapes
# the DECODE_CONFIGS grids of these projections; gdn_out's is qwen36's gdn_out_decode_1d_progcfg budget.
PROJECTION_CORE_BUDGETS = {"gdn_qkvz": 16, "gdn_out": 33, "slot_kv": 8, "slot_wo": 16}
# name: (grid cols, grid rows, per_core_N, cores that hold output) on the Galaxy grid (the DECODE_CONFIGS comment).
PROJECTION_TABLE = {
    "gdn_qkvz": (12, 2, 6, 22),
    "gdn_out": (12, 3, 3, 27),
    "slot_kv": (8, 1, 2, 8),
    "slot_wo": (12, 2, 4, 20),
}


def _galaxy_config(name, m=None):
    mm = mc.DECODE_MATMULS[name]
    return mc.decode_program_config(name, mm.m if m is None else m, mm.k, mm.n, mm.weight_dtype, GALAXY_GRID)


@pytest.mark.parametrize("name", sorted(PROJECTION_CORE_BUDGETS))
def test_projection_configs_are_the_sweeps_core_budget_programs(name):
    """Each GDN / attention entry is, field by field, the program qwen36's builder makes from the swept core budget on
    the Galaxy grid (the configs have no ==: compared as printed, every field)."""
    mm = mc.DECODE_MATMULS[name]
    qwen36 = tpc.create_matmul_1d_decode_progcfg(mm.m, mm.k, mm.n, PROJECTION_CORE_BUDGETS[name], grid_w=GALAXY_GRID.x)
    assert repr(_galaxy_config(name)) == repr(qwen36)


@pytest.mark.parametrize("name", sorted(PROJECTION_TABLE))
def test_projection_configs_match_the_documented_table(name):
    config = _galaxy_config(name)
    _, _, nt = mc.DECODE_MATMULS[name].tiles
    cores_with_output = -(-nt // config.per_core_N)
    assert (*_grid(config), config.per_core_N, cores_with_output) == PROJECTION_TABLE[name]
    assert config.in0_block_w == 8 and config.per_core_M == 1 and config.mcast_in0


def test_12_column_configs_keep_the_default_program_on_11_columns():
    """The 12-column grids need the Galaxy's 12 x 10 grid: on an 11 x 10 chip the selector keeps the default program
    and logs why; the 8 x 1 slot_kv grid fits there."""
    twelve_wide = sorted(name for name, (grid, _) in mc.DECODE_CONFIGS.items() if grid[0] > BLACKHOLE_GRID.x)
    assert twelve_wide == ["gdn_out", "gdn_qkvz", "slot_wo"]
    for name in twelve_wide:
        mm = mc.DECODE_MATMULS[name]
        assert mc.decode_program_config(name, mm.m, mm.k, mm.n, mm.weight_dtype, BLACKHOLE_GRID) is None
    kv = mc.DECODE_MATMULS["slot_kv"]
    assert mc.decode_program_config("slot_kv", kv.m, kv.k, kv.n, kv.weight_dtype, BLACKHOLE_GRID) is not None


def test_the_wide_projections_keep_the_default_program():
    """The sweep found no gain for q+gate, the folded [q | k | v | gate], the LM head; the folded [qkv | z | a | b]
    is swept, with no result recorded yet."""
    assert not {"slot_qg", "slot_qkvg", "lm_head", "gdn_qkvzab"} & set(mc.DECODE_CONFIGS)


def _galaxy_args(**overrides):
    """ModelArgs as the 2D mesh leaves them: proj_1d_decode off, interleaved GDN out weight, the switch on."""
    args = dict(is_2d_tp=True, proj_1d_decode=False, gdn_out_weight_memcfg=None, decode_matmul_configs=True)
    return SimpleNamespace(**{**args, **overrides})


@pytest.mark.parametrize(
    "args, slot_users, expected",
    [
        (_galaxy_args(), 4, True),
        (_galaxy_args(decode_matmul_configs=False), 4, False),  # switch off
        (_galaxy_args(), None, False),  # one user per row: the default programs
        (_galaxy_args(is_2d_tp=False, proj_1d_decode=True), 4, False),  # 1D mesh: qwen36's decode configs in charge
        (SimpleNamespace(decode_matmul_configs=True), 4, False),  # one device: no TP config
    ],
    ids=["galaxy", "off", "row", "1d_mesh", "no_tp"],
)
def test_projection_configs_on_the_2d_mesh_in_the_slot_layout_only(args, slot_users, expected):
    assert projection_decode_configs(args, slot_users) is expected


def test_a_sharded_gdn_out_weight_is_refused(expect_error):
    """The GDN out config skips qwen36's DRAM-sharded _row_proj branch: it needs the interleaved weight."""
    with expect_error(AssertionError, "interleaved"):
        projection_decode_configs(_galaxy_args(gdn_out_weight_memcfg="dram sharded"), 4)


def test_full_heads_keep_qwen36s_decode_branches_off():
    """The slot attention's TPAttention view: proj_1d_decode off, so qwen36's fused _qkv and _wo_proj decode branches
    never take a TP-sliced config."""
    full = _FullHeads(SimpleNamespace(proj_1d_decode=True, attn_wo_weight_memcfg=1))
    assert not full.proj_1d_decode
    assert full.attn_wo_weight_memcfg is None


def _x(rows, k):
    return SimpleNamespace(shape=(1, 1, rows, k))


def _w(name, n=None):
    mm = mc.DECODE_MATMULS[name]
    return SimpleNamespace(shape=(1, 1, mm.k, mm.n if n is None else n), dtype=mm.weight_dtype)


@pytest.fixture
def calls(monkeypatch):
    """The configs tp_common.matmul_1d_decode ran with (as printed: configs have no ==)."""
    monkeypatch.setattr(mc, "_SELECTED", {})
    seen = []
    monkeypatch.setattr(
        tpc, "matmul_1d_decode", lambda x, w, config, cfg, out_memory_config=None: seen.append(repr(config))
    )
    return seen


def _gdn(on, fuse_ab=False):
    gdn = object.__new__(Qwen38GatedDeltaNet)
    gdn.decode_matmul_configs = on
    gdn.grid = GALAXY_GRID
    folded = mc.DECODE_MATMULS["gdn_qkvzab"].n
    gdn.tw = {"qkvz": _w("gdn_qkvz", folded if fuse_ab else None), "out": _w("gdn_out")}
    gdn._fuse_ab = fuse_ab
    gdn.cfg = None
    return gdn


DIM = mc.DECODE_MATMULS["gdn_qkvz"].k
TILE = ttnn.TILE_SIZE


@pytest.mark.parametrize(
    "on, rows, fuse_ab, same_width_weight, takes_config",
    [
        (True, 4, False, False, True),  # decode
        (True, 4 * TILE, False, False, False),  # prefill
        (False, 4, False, False, False),  # switch off (or the row layout)
        (True, 4, True, False, False),  # the folded [qkv | z | a | b] weight: the default program
        (True, 4, False, True, False),  # another projection as wide as qkvz: selected by projection, not width
    ],
    ids=["decode", "prefill", "off", "folded_qkvzab", "same_width_weight"],
)
def test_gdn_qkvz_takes_its_config_by_projection(
    monkeypatch, calls, on, rows, fuse_ab, same_width_weight, takes_config
):
    base = []
    monkeypatch.setattr(TPGatedDeltaNet, "_col_proj", lambda self, *a, **k: base.append(a))
    gdn = _gdn(on, fuse_ab)
    weight = _w("gdn_qkvz") if same_width_weight else gdn.tw["qkvz"]
    gdn._col_proj(_x(rows, DIM), weight, "qwen36 progcfg")
    assert calls == ([repr(_galaxy_config("gdn_qkvz"))] if takes_config else [])
    assert len(base) == (0 if takes_config else 1)


@pytest.mark.parametrize("on, rows, takes_config", [(True, 4, True), (True, 4 * TILE, False), (False, 4, False)])
def test_gdn_out_takes_its_config_in_decode_only(monkeypatch, calls, on, rows, takes_config):
    monkeypatch.setattr(TPGatedDeltaNet, "_row_proj", lambda self, x, w: "qwen36")
    gdn = _gdn(on)
    out = gdn._row_proj(_x(rows, mc.DECODE_MATMULS["gdn_out"].k), gdn.tw["out"])
    assert calls == ([repr(_galaxy_config("gdn_out"))] if takes_config else [])
    assert (out is None) == takes_config  # the stubbed matmul_1d_decode returns None


def _slot(on, fused=False):
    attn = object.__new__(Qwen38SlotAttention)
    attn.decode_matmul_configs = on
    attn.grid = GALAXY_GRID
    attn._fused_qkv = fused
    attn.tw = {"wqkv": "qg", "wk": _w("slot_kv"), "wv": _w("slot_kv")}
    attn.compute_cfg = None
    return attn


@pytest.mark.parametrize(
    "on, rows, fused, takes_config",
    [(True, 1, False, True), (True, 2 * TILE, False, False), (False, 1, False, False), (True, 1, True, False)],
    ids=["decode", "prefill", "off", "fused"],
)
def test_slot_attention_kv_take_their_configs_in_decode_only(monkeypatch, calls, on, rows, fused, takes_config):
    monkeypatch.setattr(TPAttention, "_qkv", lambda self, x: "base")
    monkeypatch.setattr(TPAttention, "_col_proj", lambda self, x, w, progcfg: ("default", w))
    attn = _slot(on, fused)
    out = attn._qkv(_x(rows, DIM))
    if takes_config:
        assert calls == [repr(_galaxy_config("slot_kv"))] * 2 and out[0] == ("default", "qg") and len(out) == 3
    else:
        assert out == "base" and not calls


# The folded [q | k | v | gate] input projection of a full-attention layer (one user per chip) as a prefill call.
QKVG = mc.DECODE_MATMULS["slot_qkvg"]


def _prefill_qkvg(tokens, **kwargs):
    return mc.prefill_2d_config(tokens, QKVG.k, QKVG.n, QKVG.weight_dtype, GALAXY_GRID, **kwargs)


@pytest.mark.parametrize("tokens", [128, 1024, 1536, 1600])
def test_a_prefill_block_that_fits_keeps_the_automatic_program(tokens):
    """Up to 5 x 35 tiles per core (1,171,840 B) the whole block is far enough from a core's L1."""
    assert _prefill_qkvg(tokens) is None


@pytest.mark.parametrize("tokens, per_core_m, block", [(1664, 6, (3, 35)), (1792, 6, (3, 35)), (2048, 7, (7, 7))])
def test_a_prefill_block_near_the_l1_limit_is_chosen_from_the_shapes(tokens, per_core_m, block):
    """6 x 35 tiles per core need 1,390,976 B, which the Galaxy's L1 holds or not depending on a few kilobytes of other
    allocations: the block is the one ttnn falls back to (3 x 35; 7 x 7 for the 7 x 35 that never fits)."""
    config = _prefill_qkvg(tokens)
    assert (config.per_core_M, config.per_core_N) == (per_core_m, 35)
    assert (config.out_block_h, config.out_block_w) == block
    assert config.per_core_M % config.out_block_h == 0 and config.per_core_N % config.out_block_w == 0
    assert config.out_block_h % config.out_subblock_h == 0 and config.out_block_w % config.out_subblock_w == 0
    assert config.out_subblock_h * config.out_subblock_w <= mc.MAX_DEST_TILES[True]
    assert (*_grid(config), config.in0_block_w) == (GALAXY_GRID.x, GALAXY_GRID.y, 1)
    assert mc.l1_estimate(config, QKVG.weight_dtype) <= mc.PREFILL_L1_CB_BUDGET_BYTES


def test_the_whole_1792_token_block_is_the_one_at_the_l1_limit():
    whole = _prefill_qkvg(1792, budget=1 << 21)
    assert whole is None  # with room for it, the whole 6 x 35 block: the automatic program
    assert 1_388_288 < 6 * 35 * (2048 + 4096) + 2 * 6 * 2048 + 2 * 35 * 1088 < 1_393_920  # the two measured L1 states


def test_a_tighter_budget_reduces_the_block_further():
    config = _prefill_qkvg(1792, budget=512 << 10)
    assert (config.out_block_h, config.out_block_w) == (6, 7)  # 42 tiles: 3 x 35 and 2 x 35 are above 512 KB
    assert mc.l1_estimate(config, QKVG.weight_dtype) <= 512 << 10


@pytest.mark.parametrize("rows, pinned", [(1792, True), (1536, False), (1, False)], ids=["limit", "fits", "decode"])
def test_slot_attention_projection_pins_the_block_near_the_l1_limit(monkeypatch, rows, pinned):
    """Qwen38SlotAttention._col_proj: the shape-derived config for the chunk at the limit, qwen36's call otherwise."""
    monkeypatch.setattr(TPAttention, "_col_proj", lambda self, x, w, progcfg: "automatic")
    linear = []
    monkeypatch.setattr(ttnn, "linear", lambda x, w, **kwargs: linear.append(kwargs) or "pinned")
    attn = _slot(True, fused=True)
    x = SimpleNamespace(shape=(1, 1, rows, QKVG.k), dtype=ttnn.bfloat16)
    weight = SimpleNamespace(shape=(QKVG.k, QKVG.n), dtype=QKVG.weight_dtype)
    assert attn._col_proj(x, weight, None) == ("pinned" if pinned else "automatic")
    if pinned:
        assert repr(linear[0]["program_config"]) == repr(_prefill_qkvg(rows))
        assert linear[0]["memory_config"] == ttnn.DRAM_MEMORY_CONFIG


@pytest.mark.parametrize("on, rows, takes_config", [(True, 1, True), (True, 2 * TILE, False), (False, 1, False)])
def test_slot_attention_out_takes_its_config_in_decode_only(monkeypatch, calls, on, rows, takes_config):
    monkeypatch.setattr(TPAttention, "_wo_proj", lambda self, x, w: "qwen36")
    attn = _slot(on)
    out = attn._wo_proj(_x(rows, mc.DECODE_MATMULS["slot_wo"].k), _w("slot_wo"))
    assert calls == ([repr(_galaxy_config("slot_wo"))] if takes_config else [])
    assert (out == "qwen36") != takes_config
