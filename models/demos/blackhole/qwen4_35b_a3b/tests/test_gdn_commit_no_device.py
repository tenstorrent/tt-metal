# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn ``gdn_commit`` CPU tests (``env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd>/blackhole_P150.yaml python -m pytest --noconftest``):
the batched V2 commit's page / face-row / unit arithmetic (``tests/gdn_commit_model.py``, run in random order) against the per-layer ``where`` chain
of ``GdnShard.commit``, the kernel source against the host's tables and argument orders, and the host builder with a faked device.  The kernel itself
has never run on a device."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_commit_model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit as gc

KERNEL = (Path(gc.__file__).parent / "kernels" / gc.KERNEL).read_text()
CORES = 110


def flag_sets(rows):
    rng = np.random.default_rng(rows)
    one = np.zeros(rows, dtype=np.int32)
    one[rows // 2] = 1
    return {
        "all_accept": np.ones(rows, dtype=np.int32),
        "all_reject": np.zeros(rows, dtype=np.int32),
        "one_accept": one,
        "random": rng.integers(0, 2, rows).astype(np.int32),
        "word_2": np.full(rows, 2, dtype=np.int32),  # any nonzero word = advanced 2 (the where mask is != 0)
    }


def random_layers(layers, rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [
        {n: torch.randn(rows, gc.QKV_WIDTH, generator=g).bfloat16() for n in ("a", "b", "c", "w1", "w2")}
        for _ in range(layers)
    ]


# ---- ring ----------------------------------------------------------------------------------------------------------------------------
def test_tile_page_layout_roundtrip():
    x = torch.randn(32, gc.QKV_WIDTH).bfloat16()
    assert torch.equal(M.from_pages(M.to_pages(x), 32), x)
    p = M.to_pages(x)
    for lane in (0, 1, 15, 16, 31):
        for half in range(2):
            o = gc.row_offset(lane, half)
            seg = p[3][o : o + 32].copy().view(np.int16)  # page 3 = columns 96..127
            want = x[lane, 96 + 16 * half : 96 + 16 * half + 16].view(torch.int16).numpy()
            assert np.array_equal(seg, want), (lane, half)


@pytest.mark.parametrize("layers, rows", [(1, 4), (3, 4), (30, 4), (30, 8), (30, 16), (30, 32), (2, 1), (2, 17)])
def test_ring_matches_the_where_chain_in_any_order(layers, rows):
    cores = min(layers * gc.PAGES, CORES)
    host = random_layers(layers, rows, seed=layers * 100 + rows)
    for name, flags in flag_sets(rows).items():
        roles = {n: np.stack([M.to_pages(t[n]) for t in host]) for n in ("a", "b", "c", "w1", "w2")}
        M.simulate_ring(roles, flags, rows, layers, cores, seed=len(name))
        for layer, t in enumerate(host):
            want = M.where_chain(t, flags, rows)
            for role, w in zip(("a", "b", "c"), want):
                got = M.from_pages(roles[role][layer], 32)
                assert torch.equal(got, w), f"{name}: layer {layer} role {role}"
            assert torch.equal(M.from_pages(roles["w1"][layer], rows), t["w1"]), "w1 is only read"
            assert torch.equal(M.from_pages(roles["w2"][layer], rows), t["w2"]), "w2 is only read"


def test_ring_semantics_spelled_out():
    """Accepted lane: (a, b, c) <- (c, w1, w2); rejected: (b, c, w1); other lanes of the page untouched by the lane's patch."""
    rows = 4
    t = random_layers(1, rows)[0]
    flags = np.array([1, 0, 1, 0])
    roles = {n: M.to_pages(t[n])[None] for n in t}
    M.simulate_ring(roles, flags, rows, 1, gc.PAGES)
    new = {n: M.from_pages(roles[n][0], rows) for n in ("a", "b", "c")}
    for lane in range(rows):
        old = ("c", "w1", "w2") if flags[lane] else ("b", "c", "w1")
        for n, o in zip(("a", "b", "c"), old):
            assert torch.equal(new[n][lane], t[o][lane]), (lane, n)


# ---- state ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [4, 16, 32])
@pytest.mark.parametrize("chunk", [4096, 16384, 65536])
def test_state_copy_matches_where(rows, chunk, monkeypatch):
    layers = 2
    cores = min(layers * gc.PAGES, CORES)
    rng = np.random.default_rng(rows + chunk)
    pages = gc.HEADS * rows * gc.ITEM_TILES
    snap = rng.integers(0, 256, (layers, pages, gc.FP32_TILE), dtype=np.uint8)
    old = rng.integers(0, 256, (layers, pages, gc.FP32_TILE), dtype=np.uint8)
    for name, flags in flag_sets(rows).items():
        state = old.copy()
        M.simulate_state(state, snap, flags, rows, layers, cores, chunk, seed=len(name))
        want = old.copy()
        for layer in range(layers):
            for lane in range(rows):
                for head in range(gc.HEADS):
                    if int(flags[lane]) == 0:  # rejected: back to the snapshot
                        p = gc.item_page(head, lane, rows)
                        want[layer, p : p + gc.ITEM_TILES] = snap[layer, p : p + gc.ITEM_TILES]
        assert np.array_equal(state, want), name


# ---- unit plans ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("layers, rows", [(1, 4), (30, 4), (30, 16), (30, 32), (40, 32), (7, 5)])
def test_unit_plans_partition_the_work(layers, rows):
    cores = min(layers * gc.PAGES, CORES)
    ring = [u for c in range(cores) for u in gc.ring_units(layers, cores, c)]
    assert sorted(ring) == [(layer, p) for layer in range(layers) for p in range(gc.PAGES)]
    assert max(len(gc.ring_units(layers, cores, c)) for c in range(cores)) <= -(-layers * gc.PAGES // cores)
    bound = gc.max_state_units(layers, rows, cores)
    for name, flags in flag_sets(rows).items():
        per_core = [gc.state_units(flags, rows, layers, cores, c) for c in range(cores)]
        got = sorted(u for mine in per_core for u in mine)
        want = [
            (layer, lane, h)
            for layer in range(layers)
            for lane in range(rows)
            if flags[lane] == 0
            for h in range(gc.HEADS)
        ]
        assert got == sorted(want), name
        assert max(len(m) for m in per_core) <= bound, name
        assert len(set(got)) == len(got)


def test_state_units_rotate_over_banks():
    """Consecutive units of one lane go to consecutive cores and consecutive heads (= DRAM banks): the cores working at the same time spread over the banks."""
    flags = np.zeros(8, dtype=np.int32)
    firsts = [gc.state_units(flags, 8, 30, CORES, c)[0] for c in range(16)]
    assert [h for _, _, h in firsts[:8]] == list(range(8))
    assert len({lane for _, lane, _ in firsts[:8]}) == 1


# ---- kernel source vs host tables ------------------------------------------------------------------------------------------------------
def kernel_int(name):
    m = re.search(rf"\b{name}\s*=\s*(\d+)\b", KERNEL)
    assert m, name
    return int(m.group(1))


def test_kernel_constants_match_the_host():
    assert kernel_int("lane_words") == gc.LANE_WORDS and kernel_int("layer_words") == gc.LAYER_WORDS
    for name, word in (
        ("w_a", gc.W_A),
        ("w_b", gc.W_B),
        ("w_c", gc.W_C),
        ("w_w1", gc.W_W1),
        ("w_w2", gc.W_W2),
        ("w_snap", gc.W_SNAP),
        ("w_state", gc.W_STATE),
    ):
        assert kernel_int(name) == word, name
    assert (kernel_int("bf16_tile_bytes"), kernel_int("fp32_tile_bytes")) == (gc.BF16_TILE, gc.FP32_TILE)
    assert (kernel_int("face_bytes"), kernel_int("half_row_bytes"), kernel_int("item_tiles")) == (
        gc.FACE_BYTES,
        gc.HALF_ROW_BYTES,
        gc.ITEM_TILES,
    )
    assert (kernel_int("cb_ring"), kernel_int("cb_state")) == (gc.CB_RING, gc.CB_STATE)
    assert re.search(r"cb_table\s*=\s*COMMIT_ROLE", KERNEL) and (gc.CB_TABLE_RING, gc.CB_TABLE_STATE) == (0, 1)
    assert "((lane >> 4) * 2 + half) * face_bytes + (lane & 15) * half_row_bytes" in KERNEL
    assert gc.row_offset(17, 1) == (2 + 1) * 512 + 1 * 32


def test_kernel_arguments_in_host_order():
    names = ["rows", "layers", "cores", "state_chunk", "max_units", "heads", "pages"]
    for i, n in enumerate(names):
        assert re.search(rf"\b{n}\s*=\s*get_compile_time_arg_val\({i}\)", KERNEL), (n, i)
    assert "TensorAccessorArgs<7>()" in KERNEL
    chain = re.findall(r"constexpr auto (\w+_args) = TensorAccessorArgs", KERNEL)
    assert chain == ["ring_args", "w2_args", "state_args", "table_args"]
    assert re.search(r"core = get_arg_val<uint32_t>\(0\)", KERNEL) and re.search(
        r"table_addr = get_arg_val<uint32_t>\(1\)", KERNEL
    )
    assert "#if COMMIT_ROLE == 0" in KERNEL and "#else" in KERNEL


def test_kernel_patch_order_and_outputs():
    order = [KERNEL.index(s) for s in ("copy_lane(pb, pc,", "copy_lane(pc, pw1,", "copy_lane(pw1, pw2,")]
    assert order == sorted(
        order
    ), "each source must still be intact when it is used: a' <- c, then b' <- w1, then c' <- w2"
    assert re.search(r"async_write\(CoreLocalMem<uint32_t>\(pb\), ra,", KERNEL)
    assert re.search(r"async_write\(CoreLocalMem<uint32_t>\(pc\), rb,", KERNEL)
    assert re.search(r"async_write\(CoreLocalMem<uint32_t>\(pw1\), rc,", KERNEL)
    # the free-the-other-set barrier comes before the next unit's reads are issued into it
    loop = KERNEL[KERNEL.index("for (uint32_t u = core") :]
    assert loop.index("async_write_barrier") < loop.index("issue_reads(u + cores")


def test_kernel_has_no_synchronisation_primitives():
    code = "\n".join(line.split("//")[0] for line in KERNEL.splitlines())
    for banned in ("semaphore", "mailbox", "multicast", "push_back", "wait_front", "pop_front", "atomic"):
        assert banned not in code, banned


# ---- host builder with a faked device ---------------------------------------------------------------------------------------------------
class MC:
    def __init__(self, buf, sharded):
        self.buffer_type, self._sharded = buf, sharded

    def is_sharded(self):
        return self._sharded


STATE_MC = MC(ttnn.BufferType.DRAM, True)  # the one head-major layout the fake ``state_memory_config`` hands out


class FT:
    _next = 0x1000

    def __init__(self, shape, dtype, layout, buf, sharded=False, kind="x"):
        self.shape, self.dtype, self.layout, self.kind = tuple(shape), dtype, layout, kind
        FT._next += 0x10000
        self.addr, self.mc, self.host = FT._next, STATE_MC if sharded else MC(buf, sharded), None

    def memory_config(self):
        return self.mc

    def buffer_address(self):
        return self.addr


class Shard:
    def __init__(self, rows):
        self.rows = rows
        L1, DRAM = ttnn.BufferType.L1, ttnn.BufferType.DRAM
        ring_shape = (1, 1, rows, gc.QKV_WIDTH)
        self.ring = [FT(ring_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, L1, kind="ring") for _ in range(4)]
        self.w2 = FT(ring_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM, kind="w2")
        st = (gc.HEADS, rows, gc.HEAD_DIM, gc.HEAD_DIM)
        self.state = FT(st, ttnn.float32, ttnn.TILE_LAYOUT, DRAM, True, kind="state")
        self.snap = FT(st, ttnn.float32, ttnn.TILE_LAYOUT, DRAM, True, kind="state")


class Mesh:
    def compute_with_storage_grid_size(self):
        return type("G", (), {"x": 11, "y": 10})()


@pytest.fixture
def faked(monkeypatch):
    rec = dict(kernels=[], cbs=[], programs=[], runs=[], copies=[], tables=[])

    def from_torch(t, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        out = FT(t.shape, dtype, layout, ttnn.BufferType.DRAM, kind="table")
        out.host = t.clone()
        if device is not None:
            rec["tables"].append(out)
        return out

    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(gc, "_state_memory_config", lambda rows, mesh: STATE_MC)
    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(
        ttnn,
        "copy_host_to_device_tensor",
        lambda host, dev: (rec["copies"].append(host.host), setattr(dev, "host", host.host)),
    )
    monkeypatch.setattr(
        gc.fp, "accessor_args", lambda t: [hash(t.kind) % 1000, int(t.mc.buffer_type == ttnn.BufferType.L1)]
    )
    monkeypatch.setattr(
        gc.fp, "reader_kernel", lambda *a, **k: rec["kernels"].append(("reader", a, k)) or ("reader", a, k)
    )
    monkeypatch.setattr(
        gc.fp, "writer_kernel", lambda *a, **k: rec["kernels"].append(("writer", a, k)) or ("writer", a, k)
    )
    monkeypatch.setattr(gc.fp, "cb_descriptor", lambda *a: rec["cbs"].append(a) or a)
    monkeypatch.setattr(
        gc.fp, "program_descriptor", lambda ks, cbs: rec["programs"].append((ks, cbs)) or ("program", ks, cbs)
    )
    monkeypatch.setattr(gc.fp, "run_program", lambda io, prog: rec["runs"].append((io, prog)))
    return rec


def test_builder_table_and_program(faked):
    layers, rows = 30, 4
    shards = [Shard(rows) for _ in range(layers)]
    c = gc.GdnCommit(shards, Mesh())
    assert c.cores == CORES and c.layers == layers
    t = faked["tables"][0]
    assert (
        tuple(t.shape) == (1, 1, 1, gc.table_words(layers))
        and t.dtype == ttnn.uint32
        and t.layout == ttnn.ROW_MAJOR_LAYOUT
    )
    words = t.host.reshape(-1).numpy()
    assert not words[: gc.LANE_WORDS].any(), "flags start at 0"
    for layer, s in enumerate(shards):
        row = words[gc.LANE_WORDS + 8 * layer : gc.LANE_WORDS + 8 * layer + 8]
        a, b, cc, w1 = (r.addr for r in s.ring)
        assert list(row) == [a, b, cc, w1, s.w2.addr, s.snap.addr, s.state.addr, 0]
    c.run()
    ((io, prog),) = faked["runs"]
    assert io[0] is c.table and len(io) == 1 + 7 * layers
    kinds = {name: (a, k) for name, a, k in faked["kernels"]}
    (r_args, r_kw), (w_args, w_kw) = kinds["reader"], kinds["writer"]
    assert r_kw["defines"] == [("COMMIT_ROLE", "1")] and w_kw["defines"] == [
        ("COMMIT_ROLE", "0")
    ]  # NCRISC = state, BRISC = ring
    source, _, cta, rta = r_args
    assert source.endswith("gdn_commit/kernels/commit.cpp") and r_args[2] == w_args[2] and r_args[3] == w_args[3]
    scalars = [rows, layers, CORES, gc.CHUNK, gc.max_state_units(layers, rows, CORES), gc.HEADS, gc.PAGES]
    assert cta[:7] == scalars and len(cta) == 7 + 4 * 2
    assert [a for _, a in rta] == [[i, t.addr] for i in range(CORES)]
    assert sum(cb[2] * cb[3] for cb in faked["cbs"]) == gc.l1_bytes() == 53248
    assert [cb[0] for cb in faked["cbs"]] == [0, 1, 2, 3]


def test_set_accept_rewrites_only_the_flags(faked):
    shards = [Shard(8) for _ in range(3)]
    c = gc.GdnCommit(shards, Mesh())
    before = c.table.host.reshape(-1).numpy().copy()
    c.set_accept(np.array([True, False, True, True, False, False, True, False]))
    got = c.table.host.reshape(-1).numpy()
    assert list(got[:8]) == [1, 0, 1, 1, 0, 0, 1, 0] and not got[8 : gc.LANE_WORDS].any()
    assert np.array_equal(got[gc.LANE_WORDS :], before[gc.LANE_WORDS :]), "the layer addresses are constant"
    c.set_accept(np.array([2, 0, 0, 0, 0, 0, 0, 0]))
    assert c.table.host.reshape(-1).numpy()[0] == 1, "any nonzero accept word is advanced-2"
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        c.set_accept(np.ones(4))


def test_moved_buffer_is_refused(faked):
    shards = [Shard(4) for _ in range(2)]
    c = gc.GdnCommit(shards, Mesh())
    shards[1].state.addr += 0x1000
    with pytest.raises(RuntimeError, match="moved"):  # allow-pytest.raises: run with --noconftest
        c.run()
    assert not faked["runs"]


def test_set_accept_check_false_skips_only_the_address_check(faked):
    shards = [Shard(4) for _ in range(2)]
    c = gc.GdnCommit(shards, Mesh())
    shards[1].snap.addr += 0x40
    c.set_accept(
        np.array([1, 0, 1, 0]), check=False
    )  # the caller ran check_addresses this round (QWEN4_V2_FEED_THREAD=c1)
    assert list(c.table.host.reshape(-1).numpy()[:4]) == [1, 0, 1, 0]  # the flags are uploaded all the same
    with pytest.raises(RuntimeError, match="moved"):  # allow-pytest.raises: run with --noconftest
        c.set_accept(np.array([1, 0, 1, 0]))  # the default is still the audit-M2 re-check


def test_validation(faked):
    bad = Shard(4)
    bad.state.shape = (gc.HEADS, 8, gc.HEAD_DIM, gc.HEAD_DIM)
    with pytest.raises(ValueError, match="head-major"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([bad], Mesh())
    alias = Shard(4)
    alias.ring[1].addr = alias.ring[0].addr
    with pytest.raises(ValueError, match="same buffer"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([alias], Mesh())
    mixed = [Shard(4), Shard(4)]
    mixed[1].w2.kind = "other"
    with pytest.raises(ValueError, match="w2 layout"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit(mixed, Mesh())
    with pytest.raises(ValueError, match="table scratch"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([Shard(4) for _ in range(61)], Mesh())


def test_validation_audit_hardening(faked, monkeypatch):
    # M2: two layers sharing a buffer address (same buffer type) is refused up front
    twins = [Shard(4), Shard(4)]
    twins[1].state.addr = twins[0].state.addr
    with pytest.raises(ValueError, match="share an address"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit(twins, Mesh())
    # L1: an address that does not fit the uint32 table words (2 GiB itself is legal since the paged-pool window: see test_addresses_from_2gib_to_4gib_...)
    wide = Shard(4)
    wide.state.addr = 1 << 32
    with pytest.raises(ValueError, match="uint32"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([wide], Mesh())
    # L2: a sharded state that is not exactly the head-major layout
    other = Shard(4)
    other.snap.mc = MC(ttnn.BufferType.DRAM, True)
    with pytest.raises(ValueError, match="head-major DRAM layout"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([other], Mesh())
    # M2: the addresses are re-verified by every set_accept, not only by the first run
    shards = [Shard(4), Shard(4)]
    c = gc.GdnCommit(shards, Mesh())
    c.set_accept(np.array([1, 0, 1, 0]))
    shards[1].snap.addr += 0x40
    with pytest.raises(RuntimeError, match="moved"):  # allow-pytest.raises: run with --noconftest
        c.set_accept(np.array([1, 0, 1, 0]))


# ---- addresses of 2 GiB and more (W-A window 1209: QWEN4_PAGED_KV_PAGES=12512 puts the later DRAM buffers, snap / w2, above 2^31 per bank) ----------
def _words(c):
    return c._host.view(np.uint32)


def _layer_row(words, layer):
    lo = gc.LANE_WORDS + gc.LAYER_WORDS * layer
    return [int(x) for x in words[lo : lo + 7]]


def _addresses(s):
    return [r.addr for r in s.ring] + [s.w2.addr, s.snap.addr, s.state.addr]


def _high_shards():
    a, b = Shard(4), Shard(4)
    a.w2.addr, a.snap.addr, a.state.addr = 1 << 31, (1 << 31) + 0x20000, (3 << 30) + 0x1234 * 0x40
    b.w2.addr, b.snap.addr, b.state.addr = (3 << 30) + 0x100000, (1 << 32) - 0x40000, (1 << 32) - 0x20000
    return [a, b]


@pytest.mark.filterwarnings(
    "error:NumPy will stop allowing conversion of out-of-bound Python integers:DeprecationWarning"
)
def test_addresses_from_2gib_to_4gib_go_through_table_construction(faked):
    shards = _high_shards()
    c = gc.GdnCommit(
        shards, Mesh()
    )  # a bare int32 assignment of these wraps with a numpy DeprecationWarning (OverflowError on numpy 2): the view must not
    host = faked["tables"][0].host.reshape(-1).numpy()  # what ttnn.from_torch got (int32 words, uploaded as UINT32)
    assert host.dtype == np.int32
    for layer, s in enumerate(shards):
        assert _layer_row(host.view(np.uint32), layer) == _addresses(s), "the same 32 bits, read as uint32"
        assert _layer_row(_words(c), layer) == _addresses(s)
    lo = gc.LANE_WORDS
    assert host[lo + 4] < 0 and host[lo + 5] < 0 and host[lo + 6] < 0, "2 GiB and more are negative int32 words"
    assert host[lo + 0] > 0 and host[lo + 1] > 0, "the L1 ring words are small and untouched"
    assert c.max_address == (1 << 32) - 0x20000 == c.max_dram_address
    # the flags are the only words that move; the high address words survive every upload
    c.set_accept(np.array([1, 0, 1, 1]))
    up = faked["copies"][-1].reshape(-1).numpy()
    assert list(up[:4]) == [1, 0, 1, 1]
    for layer, s in enumerate(shards):
        assert _layer_row(up.view(np.uint32), layer) == _addresses(s)


def test_table_readback_of_high_addresses(faked, monkeypatch):
    c = gc.GdnCommit(_high_shards(), Mesh())
    monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda mesh, dim: None)

    def device(arr):
        monkeypatch.setattr(ttnn, "to_torch", lambda t, mesh_composer=None: torch.from_numpy(arr))

    u32 = _words(c).copy()
    for dtype in (np.uint32, np.int32):  # the device tensor may come back as either; the compare is on the 32 bits
        device(np.stack([u32, u32]).astype(np.uint32).view(dtype))
        assert c.table_matches() == [True, True], dtype
    bad = u32.copy()
    bad[gc.LANE_WORDS + 4] ^= (
        1 << 31
    )  # only the sign bit of one address word differs: a 31-bit mask would call this equal
    device(np.stack([u32, bad]))
    assert c.table_matches() == [True, False]
    bad = u32.copy()
    bad[gc.LANE_WORDS + 5] ^= 1  # and a low bit
    device(np.stack([bad, u32]))
    assert c.table_matches() == [False, True]


def test_the_table_refuses_addresses_outside_uint32(faked):
    for bad in (1 << 32, (1 << 32) + 0x40, -1):
        s = Shard(4)
        s.snap.addr = bad
        with pytest.raises(ValueError, match="uint32 table words"):  # allow-pytest.raises: run with --noconftest
            gc.GdnCommit([s], Mesh())
    s = Shard(4)
    s.snap.addr = 1 << 32
    with pytest.raises(ValueError, match=r"max 0x100000000"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([s], Mesh())  # the message carries the offending address
    edge = Shard(4)
    edge.snap.addr = (1 << 32) - 1
    assert gc.GdnCommit([edge], Mesh()).max_address == (1 << 32) - 1


def test_uniqueness_is_still_checked_above_2gib(faked):
    twins = _high_shards()
    twins[1].state.addr = twins[0].state.addr
    with pytest.raises(ValueError, match="share an address"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit(twins, Mesh())
    alias = Shard(4)
    alias.w2.addr = alias.snap.addr = (
        3 << 30
    ) + 0x40  # two DRAM buffers of one layer at one high address: _validate's own check
    with pytest.raises(ValueError, match="same buffer"):  # allow-pytest.raises: run with --noconftest
        gc.GdnCommit([alias], Mesh())


def test_low_address_words_are_byte_identical_to_the_int32_builder(faked):
    shards = [Shard(4) for _ in range(3)]
    c = gc.GdnCommit(shards, Mesh())
    old = np.zeros(gc.table_words(3), dtype=np.int32)  # the pre-fix construction: plain int32 assignment
    for layer, s in enumerate(shards):
        old[gc.LANE_WORDS + 8 * layer : gc.LANE_WORDS + 8 * layer + 7] = _addresses(s)
    assert c._host.tobytes() == old.tobytes()
    assert faked["tables"][0].host.reshape(-1).numpy().tobytes() == old.tobytes()
    assert (old >= 0).all() and c.max_address < 1 << 31


def test_address_report(faked, monkeypatch):
    import json
    from types import SimpleNamespace

    c = gc.GdnCommit(_high_shards(), Mesh())
    rep = (
        c.address_report()
    )  # the fake mesh has no allocator view: the addresses are still reported, the view is marked unavailable
    assert rep["max_addr"] == hex((1 << 32) - 0x20000) == rep["max_dram_addr"] and "unavailable" in rep["dram_view"]
    mv = SimpleNamespace(
        total_bytes_allocated_per_bank=3 << 30,
        total_bytes_free_per_bank=1 << 30,
        largest_contiguous_bytes_free_per_bank=1 << 29,
    )
    monkeypatch.setattr(ttnn, "get_memory_view", lambda mesh, bt: mv)
    monkeypatch.setattr(ttnn, "get_allocator_base_address", lambda mesh, bt: 0x100000)
    rep = c.address_report()
    assert rep["dram_hw_est"] == 0x100000 + (3 << 30) and rep["dram_free_per_bank"] == 1 << 30
    assert rep["dram_largest_free_per_bank"] == 1 << 29 and rep["dram_base"] == 0x100000
    json.dumps(rep)  # the phase line is JSON
    odd = Shard(4)  # max_dram_address is the DRAM buffers only (an L1 ring address, however high, is not DRAM headroom)
    odd.ring[0].addr = 0x70000000
    c = gc.GdnCommit([odd], Mesh())
    assert c.max_address == 0x70000000 and c.max_dram_address == max(odd.w2.addr, odd.snap.addr, odd.state.addr)


def test_boot_check_reads_the_table_back(faked, monkeypatch):
    c = gc.GdnCommit(_high_shards(), Mesh())
    monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda mesh, dim: None)
    good = np.stack([_words(c)] * 4)  # a 1x4 mesh: the table is replicated on every device
    monkeypatch.setattr(ttnn, "to_torch", lambda t, mesh_composer=None: torch.from_numpy(good))
    rep = c.boot_check()
    assert rep["table_ok"] is True and rep["max_addr"] == hex((1 << 32) - 0x20000)
    bad = good.copy()
    bad[2, gc.LANE_WORDS + 4] ^= 1 << 31  # device 2 holds a table whose high address lost its top bit
    monkeypatch.setattr(ttnn, "to_torch", lambda t, mesh_composer=None: torch.from_numpy(bad))
    with pytest.raises(RuntimeError, match=r"shard\(s\) \[2\]"):  # allow-pytest.raises: run with --noconftest
        c.boot_check()

    def boom(t, mesh_composer=None):
        raise TypeError("no device")

    monkeypatch.setattr(ttnn, "to_torch", boom)
    assert c.boot_check()["table_ok"].startswith("unreadable")  # a readback that does not answer is reported, not fatal


def test_mtp_v2_boot_prints_the_address_report():
    src = (Path(gc.__file__).parents[2] / "mtp_v2.py").read_text()
    i = src.index("self.committer = gdn_commit.GdnCommit(")
    block = src[i : i + 1400]
    assert "self.committer.boot_check()" in block and 'print(f"INFO gdn_commit table' in block
    assert 'phase("gdn_commit_constructed", layers=self.committer.layers, **rep)' in block


def test_table_readback(faked, monkeypatch):
    c = gc.GdnCommit([Shard(4)], Mesh())
    dev = c._host.astype(np.int64) & 0xFFFFFFFF
    monkeypatch.setattr(ttnn, "ConcatMeshToTensor", lambda mesh, dim: None)
    monkeypatch.setattr(ttnn, "to_torch", lambda t, mesh_composer=None: torch.from_numpy(np.stack([dev, dev])).int())
    assert c.table_matches() == [True, True]
    dev = dev.copy()
    dev[36] ^= 1  # one shard disagrees
    monkeypatch.setattr(
        ttnn,
        "to_torch",
        lambda t, mesh_composer=None: torch.from_numpy(np.stack([c._host.astype(np.int64), dev]).astype(np.int64)),
    )
    assert c.table_matches() == [True, False]


# ---- the V2 round driver ---------------------------------------------------------------------------------------------------------------
def _v2_model(committer):
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

    calls = []
    m = MtpV2Model.__new__(MtpV2Model)
    m.committer, m.ple_lane, m.driver = committer, None, None
    m._pending = True  # a round ran
    m.opts = SimpleNamespace(use_trace=False)
    m.v2 = SimpleNamespace(mutate_ring=False, set_accept=lambda acc: calls.append(("v2_masks", list(acc))))
    m.layers = [SimpleNamespace(commit_v2=lambda i=i: calls.append(("layer", i))) for i in range(3)]
    return m, calls


def test_round_commit_with_the_batched_program_skips_the_per_layer_chain():
    from types import SimpleNamespace

    calls = []
    committer = SimpleNamespace(
        set_accept=lambda a: calls.append(("flags", list(a))), run=lambda: calls.append(("run",))
    )
    m, v2calls = _v2_model(committer)
    m.commit(np.array([5, 6]), np.array([True, False]))
    assert calls == [("flags", [True, False]), ("run",)] and v2calls == []  # no mask uploads, no per-layer wheres
    m.v2.mutate_ring = True
    m._pending = True
    with pytest.raises(ValueError, match="mutation"):  # allow-pytest.raises: run with --noconftest
        m.commit(np.array([5, 6]), np.array([True, False]))


def test_round_commit_default_is_the_per_layer_chain():
    m, calls = _v2_model(None)
    m.commit(np.array([5, 6]), np.array([True, False]))
    assert calls == [("v2_masks", [True, False]), ("layer", 0), ("layer", 1), ("layer", 2)]


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv(gc.ENV, raising=False)
    assert not gc.enabled()
    monkeypatch.setenv(gc.ENV, "1")
    assert gc.enabled()


# ---- JIT compile + plan checks on the mock device (own process, no hardware) ----------------------------------------------------------------
import os  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

MOCK_SCRIPT = Path(__file__).resolve().parent / "perf" / "gdn" / "commit_mock_compile.py"
MOCK_DESC = Path(
    "/home/ttuser/ssinghal/main/tt-metal/tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
)


@pytest.mark.skipif(not MOCK_DESC.is_file(), reason="mock cluster descriptor not available")
@pytest.mark.parametrize("rows, layers", [(4, 2), (32, 30)])
def test_both_kernels_compile_and_the_plan_is_consistent_on_the_mock_device(rows, layers):
    env = {k: v for k, v in os.environ.items() if k != "TT_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[5]) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run(
        [sys.executable, str(MOCK_SCRIPT), str(rows), str(layers)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        cwd=str(Path(__file__).resolve().parents[5]),  # the kernel sources are repo-root-relative paths
    )
    out = r.stdout + r.stderr
    assert "PLAN PROBLEM" not in out, [ln for ln in out.splitlines() if "PLAN PROBLEM" in ln]
    assert "PLAN OK" in out and "COMPILED" in out, out[-3000:]


def test_driver_enforces_one_commit_per_round():
    """Audit 3, Q8: a commit is not idempotent and a replayed trace never runs Python, so the DRIVER counts: commit needs a pending round and clears it,
    a second round needs the first committed."""
    m, calls = _v2_model(None)
    m.commit(np.array([5, 6]), np.array([True, False]))
    assert not m._pending
    with pytest.raises(RuntimeError, match="no uncommitted round"):  # allow-pytest.raises: run with --noconftest
        m.commit(np.array([5, 6]), np.array([True, False]))
    assert len(calls) == 4, "the refused second commit must not touch the device"
    m._pending = True
    with pytest.raises(RuntimeError, match="not committed"):  # allow-pytest.raises: run with --noconftest
        m.round(None, None, None)


# ---- D-81 gain records (saved_us / programs_removed / product_us / ratio) ----------------------------------------------------------------------
def _load(path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    return spec, mod


def test_p3_compare_gain_record(tmp_path, capsys, monkeypatch):
    import json
    from types import SimpleNamespace

    spec, mod = _load(Path(__file__).resolve().parent / "perf" / "model" / "p3_compare.py")
    spec.loader.exec_module(mod)
    for name, us in (("off", 12170.0), ("on", 11900.0)):
        torch.save(dict(res=dict(traced=dict(replay_only=dict(median_us=us)))), tmp_path / f"{name}.pt")
    mod.gain(
        SimpleNamespace(a=str(tmp_path / "off.pt"), b=str(tmp_path / "on.pt"), programs_removed=90, B=4, est_us=135.0)
    )
    rec = json.loads(capsys.readouterr().out)
    assert (
        rec["saved_us"] == 270.0
        and rec["programs_removed"] == 90
        and rec["product_us"] == 477.0
        and rec["ratio"] == 0.57
        and rec["est_ratio"] == 2.0
    )


def test_gain_record_from_g3_logs(tmp_path, capsys, monkeypatch):
    import json
    import sys

    off, on = tmp_path / "off.log", tmp_path / "on.log"
    off.write_text('noise\n{"ev": "g3", "live": 4, "round_us": 9000.0, "commit_us": 1400.0}\n')
    on.write_text('{"ev": "built"}\n{"ev": "g3", "live": 4, "round_us": 7800.0, "commit_us": 90.0}\n')
    monkeypatch.setattr(
        sys, "argv", ["gain_record", str(off), str(on), "--programs-removed", "119", "--B", "4", "--est-us", "1300"]
    )
    spec, mod = _load(Path(__file__).resolve().parent / "perf" / "gdn" / "gain_record.py")
    spec.loader.exec_module(mod)
    rec = json.loads(capsys.readouterr().out)
    assert (
        rec["saved_us"] == 1310.0 and rec["product_us"] == 630.7 and rec["ratio"] == 2.08 and rec["est_ratio"] == 1.01
    )
