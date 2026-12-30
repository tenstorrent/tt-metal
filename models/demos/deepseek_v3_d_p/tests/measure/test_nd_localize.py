# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of measure/nd_localize.py: ttnn is faked, a mesh tensor is a list of per-chip torch tensors."""

import zlib
from types import SimpleNamespace

import pytest
import torch

import models.demos.deepseek_v3_d_p.tests.measure.nd_localize as nl

CHIPS = 2
DRAM, L1 = "DRAM", "L1"


class Tensor:
    _next = [0x1000]

    layout = "TILE"

    def __init__(self, shards, buffer_type=DRAM, address=None):
        self.shards, self.buffer_type, self.freed = [s.clone() for s in shards], buffer_type, False
        if address is None:
            address = Tensor._next[0] = Tensor._next[0] + 0x100
        self.address = address

    def buffer_address(self):
        return self.address

    def view(self):
        """Another wrapper over the same buffer (as ttnn.reshape gives)."""
        v = Tensor.__new__(Tensor)
        v.shards, v.buffer_type, v.freed, v.address = self.shards, self.buffer_type, False, self.address
        return v

    @property
    def shape(self):
        return tuple(self.shards[0].shape)

    padded_shape = shape

    def is_allocated(self):
        return not self.freed

    def memory_config(self):
        return SimpleNamespace(
            buffer_type=self.buffer_type, memory_layout="TensorMemoryLayout.INTERLEAVED", is_sharded=lambda: False
        )


def _map(f, *ts):
    return Tensor([f(*s) for s in zip(*(t.shards for t in ts))])


class FakeTtnn:
    """The ttnn surface nd_localize uses, plus a matmul and a ring_mla whose outputs a test can corrupt."""

    Tensor = Tensor
    BufferType = SimpleNamespace(DRAM=DRAM, L1=L1)
    bfloat16 = "bf16"
    TILE_LAYOUT = "TILE"

    def __init__(self):
        self.freed, self.faults = [], {}  # faults: (op name, run) -> (chip, row, col) to corrupt in the output
        self.freed_addresses = set()
        self.run = 0
        self.experimental = SimpleNamespace(tile_hash=self.tile_hash)
        self.hashed = []  # every tile_hash output, to check they are all freed
        self.transformer = SimpleNamespace(ring_mla=self.ring_mla)

    # compare and fold
    def ne(self, a, b, dtype=None):
        return _map(lambda x, y: (x != y).to(torch.bfloat16), a, b)

    def maximum(self, a, b):
        return _map(torch.maximum, a, b)

    def subtract(self, a, b, dtype=None):
        return _map(lambda x, y: x - y, a, b)

    def abs(self, a):
        return _map(torch.abs, a)

    def max(self, a):
        return _map(lambda x: x.max().reshape(1), a)

    def clone(self, a):
        return Tensor(a.shards, a.buffer_type)

    DRAM_MEMORY_CONFIG = "dram-interleaved"

    def to_memory_config(self, a, mc):
        if a.buffer_type == DRAM and not getattr(a, "nd_sharded", False):
            return a  # as ttnn: already in that memory config, so the same tensor comes back, not a copy
        self.copies = getattr(self, "copies", 0) + 1
        return Tensor(a.shards, DRAM)

    def deallocate(self, t, *args, **kwargs):
        assert t.address not in self.freed_addresses, "double free"
        t.freed = True
        self.freed.append(t)
        self.freed_addresses.add(t.address)

    def from_device(self, t):
        assert t.address not in self.freed_addresses, "read after free"
        return t

    def get_device_tensors(self, t):
        return t.shards

    def to_torch(self, s):
        return s

    def is_tensor_storage_on_device(self, t):
        return True

    def synchronize_device(self, mesh):
        self.syncs = getattr(self, "syncs", 0) + 1

    def tile_hash(self, t, memory_config=None):
        """A per-tile CRC of each shard, zero-padded to whole 32x32 tiles, as [Ht, Wt] (stands in for the device hash)."""
        if getattr(t, "unhashable", False):
            raise RuntimeError("TT_FATAL @ tensor_accessor_args.cpp:178\ninfo:\nper-core allocated buffer")

        def per_tile(x):
            ht, wt = -(-x.shape[0] // 32), -(-x.shape[1] // 32)
            padded = torch.zeros(ht * 32, wt * 32, dtype=x.dtype)
            padded[: x.shape[0], : x.shape[1]] = x
            tiles = [
                [zlib.crc32(padded[i * 32 : (i + 1) * 32, j * 32 : (j + 1) * 32].numpy().tobytes()) for j in range(wt)]
                for i in range(ht)
            ]
            return torch.tensor(tiles, dtype=torch.int64)

        out = Tensor([per_tile(x) for x in t.shards])
        self.hashed.append(out)
        return out

    # ops
    def _fault(self, name, out):
        fault = self.faults.get((name, self.run))
        if fault:
            chip, r, c = fault
            out.shards[chip][r, c] += 1
        return out

    def linear(self, a, w, program_config=None, memory_config=None, **kwargs):
        ws = w.shards if isinstance(w, Tensor) else [w] * len(a.shards)  # a device operand, or a host weight
        out = Tensor([x @ y for x, y in zip(a.shards, ws)], L1 if memory_config == L1 else DRAM)
        return self._fault(f"linear{w.shape[1]}", out)

    def ring_mla(self, q, kv, persistent_output_buffer_kv=None, **kwargs):
        for s, k in zip(persistent_output_buffer_kv.shards, kv.shards):
            s.copy_(k)  # "gathered" KV
        fault = self.faults.get(("ring_mla_gather", self.run))
        if fault:
            chip, r, c = fault
            persistent_output_buffer_kv.shards[chip][r, c] += 1
        return self._fault("ring_mla", _map(lambda x: x * 2, q)), None


PROGRAM_CONFIG = type(
    "MatmulMultiCoreReuseMultiCastProgramConfig",
    (),
    dict(
        per_core_M=1,
        per_core_N=1,
        transpose_mcast=False,
        fuse_batch=False,
        allowed_worker_cores=None,
        compute_with_storage_grid_size=SimpleNamespace(x=2, y=2),
    ),
)()


@pytest.fixture
def tt(monkeypatch):
    fake = FakeTtnn()
    monkeypatch.setattr(nl, "ttnn", fake)
    return fake


def _forward(tt, x, w1, w2, l1_middle=False):
    """Two matmuls with an elementwise op between them that is not observed; the forward frees its intermediates."""
    h = tt.linear(x, w1, program_config=PROGRAM_CONFIG, memory_config=L1 if l1_middle else DRAM)
    g = Tensor([s + 0 for s in h.shards], h.buffer_type)  # an op that is not observed
    tt.deallocate(h)
    out = tt.linear(g, w2, program_config=PROGRAM_CONFIG)
    tt.deallocate(g)
    return out


def _soak(tt, runs, l1_middle=False, persistent=None, mode="compare"):
    x = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    w1, w2 = torch.randn(64, 64), torch.randn(64, 32)
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11], shape=(1, CHIPS))
    loc, outs = nl.Localizer(mesh, mode=mode), []
    for run in range(runs):
        tt.run = run
        with loc.run():
            out = _forward(tt, x, w1, w2, l1_middle)
            if persistent is not None:
                out2, _ = tt.transformer.ring_mla(out, persistent[0], persistent_output_buffer_kv=persistent[1])
                tt.deallocate(out)
                out = out2
        outs.append(out)
    return loc


def test_first_matmul_with_matching_inputs_is_blamed_with_its_core(tt):
    tt.faults[("linear64", 2)] = (1, 40, 5)  # chip 1, row 40 col 5: block (1, 0) of 32x32 -> core (0, 1)
    loc = _soak(tt, 4)
    (line,) = loc.report()
    assert line.startswith("ND localize chip 1 (device id 11): first difference at op 0 ttnn.linear [64, 64]")
    assert "with matching inputs, output 0: 1/4096 elements differ" in line and "cores (0,1)x1" in line


def test_a_fault_between_observed_ops_blames_the_gap(tt, monkeypatch):
    # corrupt the unobserved op's output: the second matmul's input differs, the first matmul's output does not
    original = tt.linear

    def linear(a, w, **kw):
        if w.shape[1] == 32 and tt.run == 3:
            a.shards[0][0, 0] += 1
        return original(a, w, **kw)

    monkeypatch.setattr(tt, "linear", linear)
    loc = _soak(tt, 4)
    (line,) = loc.report()
    assert "chip 0" in line and "first observed difference at op 1 ttnn.linear" in line
    assert "input 0 already differ" in line and "after op 0 ttnn.linear" in line


def test_clean_soak_reports_nothing_and_frees_every_intermediate(tt):
    loc = _soak(tt, 3)
    assert loc.report() == []
    # run 0's intermediate frees are deferred to close; every later run's happen at the end of that run
    held_before = len(tt.freed)
    loc.close()
    assert len(tt.freed) > held_before
    assert sum(1 for t in tt.freed if t.buffer_type == DRAM) >= 2 * 3  # h and g of every run


def test_l1_tensors_are_not_kept(tt):
    tt.faults[("linear64", 1)] = (0, 0, 0)
    loc = _soak(tt, 3, l1_middle=True)
    (line, not_observed) = loc.report()
    # op 0's output and op 1's input are in L1: not observed, so op 1 is not blamed alone
    assert "first observed difference at op 1" in line and "with matching inputs" not in line
    assert "input 0 not observed, so the fault is in this op or an earlier one before the first observed op" in line
    assert not_observed.startswith("ND localize: ") and "L1" in not_observed


def _ring_soak(tt, runs, mode="compare"):
    kv = Tensor([torch.randn(8, 32) for _ in range(CHIPS)])
    gathered = Tensor([torch.zeros(8, 32) for _ in range(CHIPS)])
    return _soak(tt, runs, persistent=(kv, gathered), mode=mode), kv


def test_ring_mla_gather_fault_is_blamed_on_ring_mla(tt):
    tt.faults[("ring_mla_gather", 2)] = (1, 2, 3)  # ring_mla writes a bad gathered KV on chip 1; its output is fine
    loc, _ = _ring_soak(tt, 4)
    (line,) = loc.report()
    assert "chip 1" in line and "first difference at op 2 ttnn.transformer.ring_mla" in line
    assert "with matching inputs, persistent output 0: 1/256 elements differ" in line


def test_ring_mla_kv_cache_change_is_an_input_difference(tt, monkeypatch):
    loc, kv = None, None
    original = tt.linear

    def linear(a, w, **kw):  # the cache changes under the soak in run 2, before ring_mla reads it
        if w.shape[1] == 32 and tt.run == 2:
            kv.shards[1][2, 3] += 1
        return original(a, w, **kw)

    monkeypatch.setattr(tt, "linear", linear)
    kv = Tensor([torch.randn(8, 32) for _ in range(CHIPS)])
    gathered = Tensor([torch.zeros(8, 32) for _ in range(CHIPS)])
    loc = _soak(tt, 3, persistent=(kv, gathered))
    (line,) = loc.report()
    assert "chip 1" in line and "persistent input 0" in line and "already differ" in line


def test_a_buffer_reused_across_runs_is_compared_against_its_run_0_copy(tt):
    shared = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="compare")
    for run in range(4):
        tt.run = run
        with loc.run():
            if run == 3:
                shared.shards[0][0, 0] += 1  # an unobserved op writes the borrowed buffer differently
            tt.linear(shared, torch.eye(64))
    slot = loc.slots[(0, "in", 0)]
    assert slot.reason is None and slot.end_state is None and slot.gap is None
    assert loc.ref_outlived[(0, "in", 0)].address != shared.address  # run 0's state, copied before run 1 reused it
    (line,) = loc.report()
    assert "chip 0" in line and "whose input 0 already differ" in line and "before the first observed op" in line


def test_freeing_a_view_of_a_kept_tensor_is_deferred(tt):
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="compare")
    x = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    for run in range(3):
        tt.run = run
        with loc.run():
            h = tt.linear(x, torch.eye(64))
            tt.deallocate(h.view())  # frees h's buffer through another wrapper
            assert h.address not in tt.freed_addresses
    assert loc.report() == []  # run 0's h is still readable as the reference
    loc.close()
    assert h.address in tt.freed_addresses


def test_a_buffer_that_cannot_be_copied_is_not_observed_but_the_rest_is(tt, monkeypatch):
    def refuse(t):
        raise RuntimeError("TT_FATAL @ buffer.cpp:932\ninfo:\nBuffer is sharded, but no shard parameters specified")

    monkeypatch.setattr(tt, "clone", refuse)
    monkeypatch.setattr(tt, "to_memory_config", lambda t, mc: refuse(t), raising=False)
    tt.faults[("linear64", 2)] = (1, 40, 5)
    loc, _ = _ring_soak(tt, 4)
    assert loc.disabled is None
    state = [s for (c, role, j), s in loc.slots.items() if role.startswith("state")]
    assert state and all("Buffer is sharded, but no shard parameters specified" in s.reason for s in state)
    lines = loc.report()
    # every copy fails here, including the end-of-run copy of the soak's own reused input: op 0 is still named,
    # with its input listed as not observed
    assert "chip 1" in lines[0] and "first observed difference at op 0 ttnn.linear" in lines[0]
    assert any("cannot copy" in line for line in lines[1:])


def test_a_failure_after_a_run_disables_localization_but_not_the_soak(tt, monkeypatch):
    monkeypatch.setattr(tt, "ne", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("out of DRAM")))
    monkeypatch.setattr(
        nl.Localizer, "_compare", lambda self, calls: (_ for _ in ()).throw(RuntimeError("out of DRAM"))
    )
    loc, _ = _ring_soak(tt, 3)
    assert "out of DRAM" in loc.disabled
    assert loc.report()[0].startswith("ND localize stopped early")


def test_l1_tensors_are_not_referenced(tt):
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="compare")
    with loc.run():
        out = tt.linear(Tensor([torch.randn(64, 64)] * 2), torch.eye(64), memory_config=L1)
    assert loc.ref[0].tensors[("out", 0)] is None and loc.ref[0].reasons[("out", 0)] == "L1"
    assert id(out) not in loc._ref_held.by_id


def test_changed_op_sequence_stops_localization(tt):
    loc = _soak(tt, 2)
    tt.run = 2
    with loc.run():
        tt.linear(Tensor([torch.zeros(64, 64)] * 2), torch.zeros(64, 64))  # one call instead of two
    assert loc.disabled and "different ops" in loc.disabled
    with loc.run():  # no longer patches anything
        assert tt.linear.__name__ != "observed"


def test_run_0_logs_the_inventory_of_observed_tensors(tt):
    from loguru import logger

    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="INFO")
    try:
        _soak(tt, 2, l1_middle=True)
    finally:
        logger.remove(sink)
    inventory = [l for l in lines if "ND localize: op " in l]
    assert len(inventory) == 2
    assert "op 0 ttnn.linear: input 0 [64, 64] DRAM INTERLEAVED: observed" in inventory[0]
    assert "output 0 [64, 64] L1 INTERLEAVED: L1" in inventory[0]  # placement, then why it is not observed


def test_l1_tensors_of_listed_ops_are_copied_to_dram_and_the_l1_tensor_is_freed_as_usual(tt, monkeypatch):
    monkeypatch.setenv(nl.L1_OPS_ENV, "0")
    loc = _soak(tt, 3, l1_middle=True)  # op 0's output is in L1; op 1's input (made from it) too
    assert loc.slots[(0, "out", 0)].reason is None and ("out", 0) in loc.ref[0].copies  # op 0 listed: its copy
    assert loc.ref[0].places[("out", 0)] == "L1 INTERLEAVED (DRAM copy)"
    assert loc.slots[(1, "in", 0)].reason == "L1"  # op 1 not listed
    assert tt.copies == 3  # one copy per run of op 0's output
    l1_frees = [t for t in tt.freed if t.buffer_type == L1]
    assert len(l1_frees) == 2 * 3  # the forward freed its L1 tensors (h and g) each run: nothing deferred them
    loc.close()
    dram_copies_freed = [t for t in tt.freed if t.buffer_type == DRAM]
    assert len({t.address for t in dram_copies_freed}) == len(dram_copies_freed)  # no double free


def test_an_l1_fault_in_a_listed_op_gets_its_cores(tt, monkeypatch):
    monkeypatch.setenv(nl.L1_OPS_ENV, "0")
    tt.faults[("linear64", 2)] = (1, 40, 5)
    line, not_observed = _soak(tt, 4, l1_middle=True).report()
    assert "first difference at op 0 ttnn.linear [64, 64] with matching inputs" in line and "cores (0,1)x1" in line
    assert "1/4 tensors not observed (L1)" in not_observed  # op 1's L1 input: op 1 is not listed


def test_a_buffer_the_compare_refuses_is_compared_through_an_interleaved_copy(tt, monkeypatch):
    original_subtract = tt.subtract

    def subtract(a, b, dtype=None):  # ne accepts the live ND-sharded buffer, subtract refuses it (as on device)
        if getattr(b, "nd_sharded", False):
            raise RuntimeError("TT_FATAL: Physical shard shape Shape([32, 1, 1, 576]) must be tile {32, 32} sized!")
        return original_subtract(a, b, dtype)

    monkeypatch.setattr(tt, "subtract", subtract)
    kv = Tensor([torch.randn(8, 32) for _ in range(CHIPS)])
    kv.nd_sharded = True
    gathered = Tensor([torch.zeros(8, 32) for _ in range(CHIPS)])
    copies_before = getattr(tt, "copies", 0)
    loc = _soak(tt, 3, persistent=(kv, gathered))
    assert all(s.reason is None for s in loc.slots.values())
    assert tt.copies - copies_before == 2  # one temporary copy of the cache per compared run
    cache = [s for (c, role, j), s in loc.slots.items() if role == "state_in"]
    assert cache[0].via_copy and cache[0].mask is not None  # its mask survived the failed direct attempt
    assert loc.report() == []


# ---- hash mode ----


def test_hash_mode_is_the_default_and_checks_the_mode(tt, monkeypatch, expect_error):
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    assert nl.Localizer(mesh).mode == "hash"
    monkeypatch.setenv(nl.MODE_ENV, "compare")
    assert nl.Localizer(mesh).mode == "compare"
    with expect_error(ValueError, "ND_LOCALIZE_MODE"):
        nl.Localizer(mesh, mode="checksum")


def test_hash_mode_blames_the_first_matmul_by_tile_with_its_core(tt):
    tt.faults[("linear64", 2)] = (1, 40, 5)  # chip 1, tile (1, 0) of 32x32 tiles -> core (0, 1)
    loc = _soak(tt, 4, mode="hash")
    (line,) = loc.report()
    assert line.startswith("ND localize chip 1 (device id 11): first difference at op 0 ttnn.linear [64, 64]")
    assert "with matching inputs, output 0: 1/4 tiles differ" in line and "cores (0,1)x1 " in line  # counted in tiles
    assert "delta" not in line  # a hash cannot say by how much


def test_hash_mode_blames_the_gap_between_observed_ops(tt, monkeypatch):
    original = tt.linear

    def linear(a, w, **kw):
        if w.shape[1] == 32 and tt.run == 3:
            a.shards[0][0, 0] += 1
        return original(a, w, **kw)

    monkeypatch.setattr(tt, "linear", linear)
    (line,) = _soak(tt, 4, mode="hash").report()
    assert "chip 0" in line and "first observed difference at op 1 ttnn.linear" in line
    assert "input 0 already differ" in line and "after op 0 ttnn.linear" in line


def test_hash_mode_observes_l1_and_leaves_the_forward_alone(tt):
    tt.faults[("linear64", 2)] = (0, 0, 0)
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="hash")
    x = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    w1, w2 = torch.randn(64, 64), torch.randn(64, 32)
    for run in range(4):
        tt.run = run
        with loc.run():
            assert nl.ttnn.deallocate == tt.deallocate  # not wrapped: frees happen as in the plain soak
            freed_before = len(tt.freed)
            out = _forward(tt, x, w1, w2, l1_middle=True)
            assert len(tt.freed) == freed_before + 2  # the forward's L1 h and g, freed at once
        tt.deallocate(out)
    assert getattr(tt, "copies", 0) == 0  # nothing copied
    assert all(s.reason is None for s in loc.slots.values())  # L1 tensors are hashed like any other
    (line,) = loc.report()
    assert "first difference at op 0 ttnn.linear [64, 64] with matching inputs" in line


def test_hash_mode_frees_every_hash(tt):
    loc = _soak(tt, 3, mode="hash")
    assert loc.report() == []
    loc.close()
    assert tt.hashed and all(h.freed for h in tt.hashed)


def test_hash_mode_ring_mla_gather_fault_is_blamed_on_ring_mla(tt):
    tt.faults[("ring_mla_gather", 2)] = (1, 2, 3)
    loc, _ = _ring_soak(tt, 4, mode="hash")
    (line,) = loc.report()
    assert "chip 1" in line and "first difference at op 2 ttnn.transformer.ring_mla" in line
    assert "with matching inputs, persistent output 0: 1/1 tiles differ" in line


def test_hash_mode_sees_a_reused_buffer_as_the_op_read_it(tt):
    shared = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="hash")
    for run in range(4):
        tt.run = run
        with loc.run():
            if run == 3:
                shared.shards[0][0, 0] += 1  # an unobserved op writes the borrowed buffer differently
            tt.deallocate(tt.linear(shared, torch.eye(64)))
    assert loc.slots[(0, "in", 0)].reason is None and loc.slots[(0, "in", 0)].end_state is None
    (line,) = loc.report()
    assert "chip 0" in line and "whose input 0 already differ" in line and "before the first observed op" in line


def test_hash_mode_a_tensor_that_cannot_be_hashed_is_not_observed_but_the_rest_is(tt):
    tt.faults[("linear64", 2)] = (1, 40, 5)
    kv = Tensor([torch.randn(8, 32) for _ in range(CHIPS)])
    kv.unhashable = True
    gathered = Tensor([torch.zeros(8, 32) for _ in range(CHIPS)])
    loc = _soak(tt, 4, persistent=(kv, gathered), mode="hash")
    assert loc.disabled is None
    assert "per-core allocated buffer" in loc.slots[(2, "state_in", 0)].reason
    line, not_observed = loc.report()
    assert "first difference at op 0 ttnn.linear" in line and "1/8 tensors not observed (cannot hash" in not_observed


def test_hash_mode_observes_the_second_operand(tt):
    """matmul(shift, src): the activation is operand b. A fault upstream of it must not blame the matmul."""
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="hash")
    shift = Tensor([torch.eye(64) for _ in range(CHIPS)])
    src = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    for run in range(4):
        tt.run = run
        with loc.run():
            if run == 3:
                src.shards[1][5, 5] += 1  # an unobserved op upstream of the matmul goes wrong
            tt.deallocate(tt.linear(shift, src))
    assert loc.slots[(0, "in", 1)].reason is None
    (line,) = loc.report()
    assert "chip 1" in line and "whose input 1 already differ" in line and "with matching inputs" not in line


def test_report_names_ops_only_for_chips_the_soak_flagged(tt):
    tt.faults[("linear64", 2)] = (1, 40, 5)
    loc = _soak(tt, 4, mode="hash")
    assert loc.report(chips={1})[0].startswith("ND localize chip 1")
    (line,) = loc.report(chips=set())  # the soak saw nothing: a byte-only difference, listed apart
    assert line.startswith("ND localize: observed tensors differ on chips [1], whose outputs the soak found identical")


def test_report_says_when_no_observed_tensor_differed_on_a_flagged_chip(tt):
    """The soak can fail on a chip whose observed tensors all match (an unobserved op went wrong): the report says so,
    with how much was observed, instead of printing nothing."""
    (line,) = _soak(tt, 4, mode="hash").report(chips={1})
    assert line.startswith("ND localize: no observed tensor differed (") and line.endswith(" observed)")
    assert _soak(tt, 4, mode="hash").report(chips=set()) == []  # the soak passed: nothing to say


def test_report_names_flagged_chips_where_no_observed_tensor_differed(tt):
    tt.faults[("linear64", 2)] = (1, 40, 5)  # chip 1 only
    lines = _soak(tt, 4, mode="hash").report(chips={0, 1})
    assert any(l.startswith("ND localize chip 1") for l in lines)
    assert any(l.startswith("ND localize: no observed tensor differed on chips [0] (") for l in lines)


def test_a_forward_that_raises_stops_localization_without_hiding_the_error(tt, expect_error):
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="hash")
    x = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    with loc.run():
        tt.deallocate(tt.linear(x, torch.eye(64)))
    run_0_hashes = len(tt.hashed)
    with expect_error(RuntimeError, "device hang"):
        with loc.run():
            tt.linear(x, torch.eye(64))
            raise RuntimeError("device hang")
    assert loc.disabled == "run 1 raised before it finished"
    assert all(h.freed for h in tt.hashed[run_0_hashes:])  # the failed run's hashes are freed


def test_determinism_tensors_rejects_outputs_it_cannot_compare(monkeypatch, expect_error):
    from tt_py_test_utils_common.measure import determinism

    monkeypatch.setattr(determinism.ttnn, "Tensor", Tensor)
    t = Tensor([torch.zeros(1)])
    assert determinism.tensors([t, (t,)]) == [t, t]
    with expect_error(TypeError, "dict"):
        determinism.tensors({"out": t})


def test_hash_mode_keeps_what_a_tensor_showed_before_it_could_no_longer_be_hashed(tt, monkeypatch):
    """Op 0 goes wrong in run 1; from run 3 on its output cannot be hashed. Op 0 must still be blamed, not op 1."""
    tt.faults[("linear64", 1)] = (1, 40, 5)
    original = tt.linear

    def linear(a, w, **kw):
        out = original(a, w, **kw)
        if w.shape[1] == 64 and tt.run >= 3:
            out.unhashable = True
        return out

    monkeypatch.setattr(tt, "linear", linear)
    loc = _soak(tt, 5, mode="hash")
    line, stopped = loc.report()
    assert "chip 1" in line and "first difference at op 0 ttnn.linear [64, 64] with matching inputs" in line
    assert "tensors observed only until (run 3:" in stopped


def test_hash_mode_a_tensor_lost_before_any_difference_does_not_vouch_for_its_op(tt, monkeypatch):
    """Op 0's output stops being hashed in run 1, then op 0 goes wrong in run 2: op 0 cannot be called good."""
    tt.faults[("linear64", 2)] = (1, 40, 5)
    original = tt.linear

    def linear(a, w, **kw):
        out = original(a, w, **kw)
        if w.shape[1] == 64 and tt.run >= 1:
            out.unhashable = True
        return out

    monkeypatch.setattr(tt, "linear", linear)
    line = _soak(tt, 4, mode="hash").report()[0]
    assert "first observed difference at op 1 ttnn.linear" in line and "after op 0" not in line


def test_hash_mode_expands_tile_masks_only_for_outputs_with_a_core_map(tt, monkeypatch):
    expanded = []
    real = nl._tile_mask_to_elements
    monkeypatch.setattr(nl, "_tile_mask_to_elements", lambda m, s: expanded.append(s) or real(m, s))
    tt.faults[("ring_mla_gather", 2)] = (1, 2, 3)
    loc, _ = _ring_soak(tt, 4, mode="hash")
    (line,) = loc.report()
    assert "first difference at op 2 ttnn.transformer.ring_mla" in line and expanded == []


def test_buffer_identity_includes_the_buffer_type():
    """L1 and DRAM addresses are separate spaces: an L1 tensor at a held DRAM tensor's address is not that tensor."""
    dram, l1 = Tensor([torch.zeros(2, 2)], DRAM, address=0x4000), Tensor([torch.zeros(2, 2)], L1, address=0x4000)
    held = nl._Held()
    held.add(dram)
    assert held.key(dram) is not None and held.key(dram.view()) is not None and held.key(l1) is None


def test_first_line_of_an_exception_never_raises():
    assert nl._first_line(AssertionError()) == "AssertionError"
    assert nl._first_line(RuntimeError("\n  \nthe message")) == "the message"
    assert nl._first_line(RuntimeError("TT_FATAL\ninfo: x\nthe cause\nbacktrace: y")) == "the cause"


def test_run_0_frees_the_forward_asked_for_happen_at_close(tt, monkeypatch):
    made = []
    original = tt.linear
    monkeypatch.setattr(tt, "linear", lambda a, w, **kw: made.append(out := original(a, w, **kw)) or out)
    loc = _soak(tt, 3)
    run_0_h = made[0]  # op 0's output in run 0: a reference, and the forward frees it
    assert not run_0_h.freed
    loc.close()
    assert run_0_h.freed


def test_a_bad_localize_setting_does_not_stop_the_soak(monkeypatch):
    from tt_py_test_utils_common.measure import determinism

    monkeypatch.setenv(nl.MODE_ENV, "checksum")
    assert determinism._start_localizer(lambda: nl.Localizer(SimpleNamespace(get_device_ids=lambda: [10, 11]))) is None


def test_a_change_to_a_reused_buffer_in_run_1_is_seen(tt):
    """Run 1 overwrites the buffer run 0 read; compared against run 0's copy, a change made only in run 1 shows as
    that input differing."""
    shared = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="compare")
    for run in range(4):
        tt.run = run
        with loc.run():
            if run == 1:
                shared.shards[1][0, 0] += 1  # changed in run 1 and kept
            tt.linear(shared, torch.eye(64))
    (line,) = loc.report()
    assert "chip 1" in line and "whose input 0 already differs" in line


def test_without_a_run_0_copy_the_run_that_shows_the_reuse_does_not_vouch_for_the_buffer(tt, monkeypatch):
    """When run 0's state cannot be copied, the run that first reuses the buffer is not compared: a change there must
    not let the op be blamed with matching inputs."""
    original = tt.clone

    def clone(a):
        if tt.run == 0:
            raise RuntimeError("clone refused")
        return original(a)

    monkeypatch.setattr(tt, "clone", clone)
    shared = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="compare")
    for run in range(4):
        tt.run = run
        with loc.run():
            if run == 1:
                shared.shards[1][0, 0] += 1
            tt.linear(shared, torch.eye(64))
    line, gap = loc.report()
    assert "chip 1" in line and "with matching inputs" not in line and "input 0 not observed" in line
    assert "not compared in one run (run 1: buffer reused across runs" in gap


def test_a_collective_is_not_blamed_for_a_difference_in_a_peers_input(tt, monkeypatch):
    """matmul_reduce_scatter's output on chip 0 depends on chip 1's input: a fault upstream on chip 1 that shows on
    chip 0 only through the collective is not blamed on the collective."""

    def mrs(a, w, **kw):  # each chip's output is the sum over chips of a @ w
        total = sum(x @ w for x in a.shards)
        return Tensor([total.clone() for _ in a.shards])

    monkeypatch.setattr(tt, "experimental", SimpleNamespace(tile_hash=tt.tile_hash, matmul_reduce_scatter_prefill=mrs))
    x = Tensor([torch.randn(64, 64) for _ in range(CHIPS)])
    mesh = SimpleNamespace(get_device_ids=lambda: [10, 11])
    loc = nl.Localizer(mesh, mode="hash")
    for run in range(3):
        tt.run = run
        with loc.run():
            a = Tensor([s.clone() for s in x.shards])
            if run == 2:
                a.shards[1][0, 0] += 1  # an unobserved op goes wrong on chip 1
            tt.experimental.matmul_reduce_scatter_prefill(a, torch.eye(64))
    lines = loc.report(chips={0, 1})
    chip_0 = next(l for l in lines if l.startswith("ND localize chip 0"))
    chip_1 = next(l for l in lines if l.startswith("ND localize chip 1"))
    assert "inputs match on this chip but differ on chips [1]" in chip_0 and "with matching inputs" not in chip_0
    assert "input 0 already differs" in chip_1


def test_a_copy_that_would_alias_the_caller_s_buffer_is_refused(tt, monkeypatch, expect_error):
    def refuse(t):
        raise RuntimeError("clone refused")

    monkeypatch.setattr(tt, "clone", refuse)
    live = Tensor([torch.randn(4, 4) for _ in range(CHIPS)])  # interleaved DRAM: to_memory_config hands it back
    with expect_error(RuntimeError, "makes no copy"):
        nl._copy(live)
    slot = nl.Slot()
    monkeypatch.setattr(nl, "_fold_into", lambda *a: (_ for _ in ()).throw(RuntimeError("eltwise refused")))
    with expect_error(RuntimeError, "makes no copy"):
        nl._fold_both(slot, live, live)
    assert not live.freed  # the live tensor was neither kept as a copy nor freed as a temporary
