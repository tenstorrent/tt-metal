# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Weight converter (``convert/``) on a synthetic Qwen4-family checkpoint, CPU only, no device.

Gate 1 (round trip) and gate 2 (re-assembly vs the reference with mutation checks) for every recipe, restart semantics,
flag variants and registry coverage. The real-checkpoint run lives in ``test_convert_real_checkpoint.py``.
"""

import dataclasses
import os
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import PLE_METADATA, expected_shapes
from models.demos.blackhole.qwen4_35b_a3b.convert import run, store
from models.demos.blackhole.qwen4_35b_a3b.convert.check import CHECKS, close, unpack_experts, verify_units
from models.demos.blackhole.qwen4_35b_a3b.convert.recipes import RECIPES, Ctx, Flags, pack_experts, run_recipe, units
from models.demos.blackhole.qwen4_35b_a3b.synthetic import synthetic_source, tiny_config

# hidden 256 / expert inter 512 / 16 experts: the real family's tile structure (inter >= 8 tiles for the ring, 4 experts per chip)
MID = dict(hidden_size=256, moe_intermediate_size=512, shared_expert_intermediate_size=512)


class SyntheticCheckpoint:
    """The slice of ``Qwen4Checkpoint`` the converter uses, over an in-memory source."""

    ckpt_id = "synthetic0000000000"
    root = Path("synthetic")

    def __init__(self, seed: int = 0, **overrides):
        self.config = tiny_config(**{**MID, **overrides})
        self.source = synthetic_source(self.config, seed=seed, dtype=torch.bfloat16)

    def tensor(self, name):
        return self.source.tensor(name)

    def tensor_slice(self, name, selection):
        return self.source.tensor_slice(name, selection)


BOTH = Flags(moe_split="both")


@pytest.fixture(scope="module")
def ckpt():
    return SyntheticCheckpoint()


@pytest.fixture(scope="module")
def converted(ckpt, tmp_path_factory):
    root = tmp_path_factory.mktemp("weights")
    rows = run.convert(ckpt, root, "all", BOTH, log=lambda *_: None)
    return root, rows


def _load(root, unit):
    return lambda name: store.load_torch(root / unit, name, verify=True)


def _ctx(ckpt, prefix, flags=BOTH):
    return Ctx(ckpt.config, ckpt, prefix, flags)


def _all_steps(ckpt, flags=BOTH):
    for unit, u in units(ckpt.config, flags).items():
        for recipe, prefix in u.steps:
            yield unit, recipe, prefix


# ---------------------------------------------------------------------------------------------- registry
def test_every_checkpoint_tensor_is_covered_or_explicitly_host_side(ckpt):
    covered = set()
    for _, recipe, prefix in _all_steps(ckpt):
        for out in run_recipe(recipe, _ctx(ckpt, prefix)):
            covered.update(out.sources)
    want = set(expected_shapes(ckpt.config))
    host_side = {n for n in want if ".ngram_embedding.shard_" in n or n.rsplit(".", 1)[-1] in PLE_METADATA}
    assert host_side and covered <= want
    assert want - covered == host_side, sorted(want - covered - host_side)[:5]


def test_declared_outputs_match_what_every_recipe_produces(ckpt):
    for _, recipe, prefix in _all_steps(ckpt):
        assert tuple(o.name for o in run_recipe(recipe, _ctx(ckpt, prefix))) == RECIPES[recipe].outputs


def test_unknown_layout_is_rejected(ckpt, expect_error):
    with expect_error(ValueError, "no layout"):
        run_recipe("router", _ctx(ckpt, "model.language_model.layers.0", Flags(layout="p2")))


def test_units_follow_the_config_layer_types(ckpt):
    plan = units(ckpt.config, BOTH)
    assert list(plan) == ["global", "layer00", "layer01", "layer02", "layer03", "mtp0"]
    kinds = {u: [r for r, _ in plan[u].steps] for u in plan}
    assert kinds["layer01"][0] == "gdn" and "ple" in kinds["layer01"] and "ple" not in kinds["layer00"]
    assert kinds["layer03"][0] == "qsa" and kinds["mtp0"][2] == "qsa"  # the MTP layer is a QSA layer
    assert all("experts_ep4" in k and "experts_ep2tp2" in k for u, k in kinds.items() if u != "global")


# ---------------------------------------------------------------------------------------------- gate 1 and 2
def test_every_unit_converts_round_trips_and_reassembles_to_the_reference(ckpt, converted):
    root, rows = converted
    assert all(not r.get("skipped") for r in rows) and len(rows) == sum(
        len(u.steps) for u in units(ckpt.config, BOTH).values()
    )
    results = verify_units(ckpt, root, "all", BOTH, log=lambda *_: None)
    bad = [(u, r, x.label, x.detail) for u, r, x in results if not x.ok]
    assert not bad and len(results) > 150, bad[:5]


def test_manifests_describe_the_files(ckpt, converted):
    root, _ = converted
    index = run.write_index(root, ckpt, BOTH)
    assert index["ckpt_id"] == ckpt.ckpt_id and index["disk_bytes"] > 0 and index["chips"] == 4
    entry = store.read_entry(root / "layer00", "gdn_in")
    assert entry["recipe"] == "gdn" and entry["recipe_version"] == RECIPES["gdn"].version and entry["dtype"] == "bfp8"
    assert entry["sources"][0].endswith("layers.0.linear_attn.in_proj_qkv.weight") and entry["shape"] == [256, 256]
    assert sorted(entry["files"]) == ["0", "1", "2", "3"]
    for info in entry["files"].values():
        path = root / "layer00" / "gdn_in" / info["file"]
        assert path.stat().st_size == info["bytes"] and store.sha256_file(path) == info["sha256"]
        assert 0 < info["payload_bytes"] < info["bytes"]
    assert entry["disk_bytes"] == sum(i["bytes"] for i in entry["files"].values())


def test_replicated_tensors_are_one_file_with_hard_links(converted):
    root, _ = converted
    entry = store.read_entry(root / "global", "embedding")
    assert entry["replicated"] and entry["disk_bytes"] == entry["files"]["0"]["bytes"]
    inodes = {(root / "global" / "embedding" / f"chip{c}.tensorbin").stat().st_ino for c in range(4)}
    assert len(inodes) == 1
    assert {i["sha256"] for i in entry["files"].values()} == {entry["files"]["0"]["sha256"]}
    distinct = store.read_entry(root / "layer00", "gdn_in")
    assert not distinct["replicated"] and len({i["sha256"] for i in distinct["files"].values()}) == 4


def test_per_chip_files_load_as_one_host_mesh_tensor(converted):
    root, _ = converted
    mesh = store.load_mesh_host(root / "layer00", "gdn_out")
    per_chip = store.load_torch(root / "layer00", "gdn_out")
    shards = store.ttnn.get_device_tensors(mesh)
    assert len(shards) == 4 and all(torch.equal(store.ttnn.to_torch(s), per_chip[i]) for i, s in enumerate(shards))


def test_no_tensor_device_was_opened(converted):
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH")
    assert not [fd for fd in os.listdir("/proc/self/fd") if "tenstorrent" in os.path.realpath(f"/proc/self/fd/{fd}")]


# ---------------------------------------------------------------------------------------------- mutation checks
def _swapped(load, name, i, j):
    def inner(n):
        data = dict(load(n))
        if n == name:
            data[i], data[j] = data[j], data[i]
        return data

    return inner


SHARDED = [  # (unit, recipe, prefix kind, tensor): per-chip DIFFERENT data, so swapping two chips must be caught
    ("layer00", "gdn", "gdn_in"),
    ("layer00", "gdn", "gdn_out"),
    ("layer00", "gdn", "gdn_conv_taps"),
    ("layer00", "gdn", "gdn_dt_bias"),
    ("layer00", "gdn", "gdn_neg_exp_A"),
    ("layer03", "qsa", "qsa_qkvgi"),
    ("layer03", "qsa", "qsa_out"),
    ("layer00", "shared", "shared_gate_up"),
    ("layer00", "shared", "shared_down"),
    ("global", "lm_head", "lm_head"),
    ("layer00", "experts_ep4", "experts_w0_w1"),
    ("layer00", "experts_ep4", "experts_w2"),
    ("layer00", "experts_ep2tp2", "experts_ep2tp2_w0_w1"),
    ("layer00", "experts_ep2tp2", "experts_ep2tp2_w2"),
]


def _prefix(ckpt, unit, recipe):
    return dict(units(ckpt.config, BOTH)[unit].steps)[recipe]


@pytest.mark.parametrize("unit,recipe,name", SHARDED)
def test_swapping_two_chips_shards_fails_the_reassembly(ckpt, converted, unit, recipe, name):
    root, _ = converted
    ctx = _ctx(ckpt, _prefix(ckpt, unit, recipe))
    load = _load(root, unit)
    assert all(r.ok for r in CHECKS[recipe](ctx, load))  # the unmutated files pass
    pairs = [(0, 1), (1, 2), (0, 3)]  # QSA: chips 0/2 and 1/3 are identical by design, so only cross-head pairs differ
    detected = 0
    for i, j in pairs:
        a, b = load(name)[i], load(name)[j]
        if torch.equal(a, b):
            continue
        detected += not all(r.ok for r in CHECKS[recipe](ctx, _swapped(load, name, i, j)))
        assert detected, f"swap({i},{j}) of {name} went unnoticed"
    assert detected


REPLICATED = [
    ("layer00", "hc_attn", "attn_down_inject"),
    ("layer00", "hc_mlp", "mlp_up"),
    ("layer00", "hc_mlp", "mlp_norm_scale"),
    ("global", "hc_mixer", "mixer_down"),
    ("layer00", "router", "router"),
    ("layer00", "shared", "shared_scalar_gate"),
    ("layer03", "qsa", "qsa_q_norm"),
    ("global", "embedding", "embedding"),
    ("mtp0", "mtp_fuse", "mtp_fc_hidden"),
    ("layer01", "ple", "ple_kv"),
    ("layer00", "gdn", "gdn_norm"),
]


@pytest.mark.parametrize("unit,recipe,name", REPLICATED)
def test_a_corrupted_replica_fails(ckpt, converted, unit, recipe, name):
    root, _ = converted
    ctx = _ctx(ckpt, _prefix(ckpt, unit, recipe))
    load = _load(root, unit)

    def corrupt(n):
        data = {c: t.clone() for c, t in load(n).items()}
        if n == name:
            flat = data[2].reshape(-1)
            flat[flat.numel() // 2] += 1.0
        return data

    assert any(not r.ok for r in CHECKS[recipe](ctx, corrupt))


def test_experts_missing_duplicated_or_swapped_experts_fail(ckpt, converted):
    root, _ = converted
    ctx = _ctx(ckpt, _prefix(ckpt, "layer00", "experts_ep4"))
    load = _load(root, "layer00")

    def with_chip1_equal_chip0(n):
        data = dict(load(n))
        data[1] = data[0]
        return data

    assert any(not r.ok for r in CHECKS["experts_ep4"](ctx, with_chip1_equal_chip0))
    ctx2 = _ctx(ckpt, _prefix(ckpt, "layer00", "experts_ep2tp2"))
    # EP2xTP2: chips 0/1 are the two intermediate halves of the same experts: swapping them is caught, so is a chip 1 == chip 0
    assert any(
        not r.ok
        for r in CHECKS["experts_ep2tp2"](
            ctx2, _swapped(_swapped(load, "experts_ep2tp2_w0_w1", 0, 1), "experts_ep2tp2_w2", 0, 1)
        )
    )


def test_the_quantization_bound_is_tight_enough_to_catch_a_wrong_scale():
    g = torch.Generator().manual_seed(0)
    ref = torch.randn(64, 128, generator=g).bfloat16()
    got = store.ttnn.to_torch(store.to_host(ref, "bfp8", "tile")).to(torch.bfloat16)
    assert close("exact bfp8 round trip", got, ref, "bfp8").ok
    assert not close("scaled by 1.02", got * 1.02, ref, "bfp8").ok
    assert not close("bf16 must be exact", ref + 2.0**-8, ref, "bf16").ok


def test_expert_packing_inverse_is_a_permutation():
    hidden, inter, e = 256, 512, 3
    g = torch.Generator().manual_seed(1)
    w0, w1 = (torch.randn(1, e, hidden, inter, generator=g).bfloat16() for _ in range(2))
    w2 = torch.randn(1, e, inter, hidden, generator=g).bfloat16()
    p01, p2 = pack_experts(w0, w1, w2, ring=8)
    r0, r1, r2 = unpack_experts(p01.float(), p2.float(), hidden, inter, 8)
    assert torch.equal(r0, w0[0].float()) and torch.equal(r1, w1[0].float()) and torch.equal(r2, w2[0].float())


@pytest.mark.parametrize("inter", [512, 256], ids=["ep4_inter512", "ep2tp2_inter256"])
def test_packed_expert_shapes_match_the_device_side_shard_specs(inter):
    """The per-bank row counts of the packed tensors equal what ``get_weight_mem_configs`` (the device-side HEIGHT_SHARDED
    spec the experts agent loads them with) computes, at the real hidden size and ring 8: the files can be sharded as they are.
    """
    from ttnn.experimental import moe_compute_utils as mcu

    hidden, e, ring = 2048, 2, 8
    ht, nt = hidden // 32, inter // 32
    p01, p2 = pack_experts(
        *(torch.zeros(1, e, *shape).bfloat16() for shape in ((hidden, inter),) * 2 + ((inter, hidden),)), ring
    )
    tpt = mcu._tiles_per_txn(ht, nt, False, ring)
    assert p01.shape[0] == p2.shape[0] == ring and p01.shape[-1] == p2.shape[-1] == mcu.W0_W1_BLOCK_TILES_W * 32
    assert p01.shape[2] * p01.shape[3] * p01.shape[4] == e * mcu.w0_w1_bank_rows_per_expert(ht, nt, ring, ring, tpt)
    assert p2.shape[2] * p2.shape[3] * p2.shape[4] == e * mcu.w2_core_rows_per_expert(
        ht, nt, ring, tpt
    )  # 1 ring core per bank


# ---------------------------------------------------------------------------------------------- restart and variants
def _digest(root):
    return {str(p.relative_to(root)): store.sha256_file(p) for p in sorted(root.rglob("*.tensorbin"))}


def test_a_killed_run_resumes_at_the_first_missing_entry_and_ends_identical(ckpt, tmp_path):
    clean = tmp_path / "clean"
    run.convert(ckpt, clean, "0,3", Flags(), log=lambda *_: None)
    crash = tmp_path / "crash"
    real, calls = store.write_out, []

    def dies_on_the_eighth_tensor(unit_dir, out, identity, chips=4, **kw):
        calls.append(out.name)
        if len(calls) == 8:
            (unit_dir / out.name).mkdir(parents=True, exist_ok=True)
            (unit_dir / out.name / "chip0.tmp.tensorbin").write_bytes(b"half written")  # what SIGTERM leaves behind
            raise KeyboardInterrupt("killed")
        return real(unit_dir, out, identity, chips, **kw)

    store.write_out = dies_on_the_eighth_tensor
    try:
        with pytest.raises(KeyboardInterrupt):  # allow-pytest.raises: the simulated SIGTERM, not an op error
            run.convert(ckpt, crash, "0,3", Flags(), log=lambda *_: None)
    finally:
        store.write_out = real
    done = sorted(p.parent.name for p in crash.rglob("manifest.json") if p.parent != crash)
    assert done == sorted(calls[:7]) and not store.manifest_path(crash / "layer00", calls[7]).exists()
    log = []
    rows = run.convert(ckpt, crash, "0,3", Flags(), log=log.append)
    assert [r["recipe"] for r in rows if r.get("skipped")] == [
        "gdn"
    ], "gdn (6 tensors) was complete, hc_attn (1 of 3) and the rest were redone"
    assert _digest(crash) == _digest(clean)
    assert all(
        store.entry_ok(crash / u, o, {})
        for u in ("layer00", "layer03")
        for o in os.listdir(crash / u)
        if (crash / u / o).is_dir()
    )
    again = run.convert(ckpt, crash, "0,3", Flags(), log=lambda *_: None)
    assert all(r.get("skipped") for r in again)


def test_a_recipe_version_bump_rewrites_only_that_recipe(ckpt, tmp_path, monkeypatch):
    run.convert(ckpt, tmp_path, "0", Flags(), log=lambda *_: None)
    monkeypatch.setitem(
        RECIPES, "router", dataclasses.replace(RECIPES["router"], version=RECIPES["router"].version + 1)
    )
    rows = run.convert(ckpt, tmp_path, "0", Flags(), log=lambda *_: None)
    assert [r["recipe"] for r in rows if not r.get("skipped")] == ["router"]


def test_flags_invalidate_only_the_recipes_that_use_them(ckpt, tmp_path):
    run.convert(ckpt, tmp_path, "3", Flags(), log=lambda *_: None)
    rows = run.convert(ckpt, tmp_path, "3", Flags(hc_dtype="bfp8", qg_interleaved=True), log=lambda *_: None)
    assert sorted(r["recipe"] for r in rows if not r.get("skipped")) == ["hc_attn", "hc_mlp", "qsa"]
    results = verify_units(ckpt, tmp_path, "3", Flags(hc_dtype="bfp8", qg_interleaved=True), log=lambda *_: None)
    assert all(x.ok for _, _, x in results)
    assert store.read_entry(tmp_path / "layer03", "attn_down_inject")["dtype"] == "bfp8"
    assert store.read_entry(tmp_path / "layer03", "qsa_qkvgi")["meta"]["qg_interleaved"] is True


def test_a_different_checkpoint_id_is_never_taken_for_converted(ckpt, tmp_path):
    run.convert(ckpt, tmp_path, "0", Flags(), log=lambda *_: None)
    other = SyntheticCheckpoint(seed=1)
    other.ckpt_id = "other00000000000"
    rows = run.convert(other, tmp_path, "0", Flags(), log=lambda *_: None)
    assert not any(r.get("skipped") for r in rows)


def test_conversion_is_deterministic(ckpt, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run.convert(ckpt, a, "3", Flags(), log=lambda *_: None)
    run.convert(ckpt, b, "3", Flags(), log=lambda *_: None)
    assert _digest(a) == _digest(b)
