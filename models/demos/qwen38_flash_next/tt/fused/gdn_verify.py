# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The GDN recurrence of a speculative verify step as one program: every user's k + 1 inputs back to back, each prefix
state kept in a slot (phase99 Round 2). UNVALIDATED: the kernels have never been compiled or run.

    o[t * B + b], slot t of user b = the T=1 gated delta rule step of input t, from slot sel[b] for t = 0, else from
    the state after input t - 1

gdn_decode's three kernels (ttnn/cpp/ttnn/operations/transformer/gdn_decode/device/kernels) with a token loop inside
each work unit (user b, value head j, V-column tile vt), the state column kept in L1 between tokens:
- reader: sel[b] (one page, once), the state column at slot sel[b] (once per unit, not once per token), then each
  token's q / k rows and columns, v row, g and beta of input row t * B + b (token-major, as VerifyPass rows);
- compute: gdn_decode's step per token, the same ops in the same order, so input t's o and state are bitwise those of
  t + 1 gdn_decode calls; the new state goes to the writer and, but for the last token, back into compute (cb_hn);
- writer: o rows, and the state after input t into slot t.

Prefix slots: slot 0 is the live state [B, H, K, V] the plain decode reads and updates in place (gdn_decode), slots
1 .. S - 1 are the blocks of `ahead` [(S - 1) * B, H, K, V]. After the host accepts kept = a + 1 inputs of user b, the
state the next pass must start from is in slot a, so the host writes sel[b] = a (tt/gdn_slots.py) and nothing is
copied: the commit of the recurrent state is gone. tokens = 1 with sel = 0 is exactly gdn_decode's step.

Work split: B * H * Vt units over the compute grid (fp.split_work), as gdn_decode's split_work_to_cores.

Grouped (QWEN38_GDN_VERIFY_GROUPED, kernels/gdn_verify_grouped): the consecutive units of a core with the same (user,
head) are one group: their state columns are read together, and per token q, k, g, beta are read and the token's
scalars (norms, q . k, exp(g), beta products: about 12 of a unit-token's ~24 tile matmuls and its SFPU block) made
once for the group, not once per unit. At 192 units on a 110-core grid, cores 0 .. 81 hold two units of one head
(split_work starts them at even units, Vt = 4), so the slowest cores make the scalars once instead of twice per token.
Each unit sees the same ops on the same values: bitwise the ungrouped kernels'.
"""

import os
import struct

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp

NAME = "gdn_verify"
KERNELS = {k: fp.kernel_source(NAME, f"{k}.cpp") for k in ("reader", "compute", "writer")}
GROUPED_KERNELS = {k: fp.kernel_source(f"{NAME}_grouped", f"{k}.cpp") for k in ("reader", "compute", "writer")}
GROUPED_ENV = "QWEN38_GDN_VERIFY_GROUPED"


def grouped_default():
    """The grouped kernels (module docstring). Off by default until the Galaxy has compiled and run them: they were
    written offline (2026-11-27); test_galaxy_gdn_verify's bitwise test against the ungrouped kernels and gdn_decode,
    then GDN_VERIFY_BENCH_TRACED (per extra token 22.9 us ungrouped, 11-24) decide. QWEN38_GDN_VERIFY_GROUPED=1."""
    return os.getenv(GROUPED_ENV, "0") == "1"


# sel: one uint32 per user in one row-major row of SEL_WIDTH (the reader's single 128 B page); users <= SEL_WIDTH.
SEL_WIDTH = 32
SEL_PAGE_BYTES = SEL_WIDTH * 4

# The CB plan, gdn_decode's (gdn_decode_program_factory.cpp) plus cb_hn / cb_hn32 and cb_sel. Each entry is one L1
# buffer: (its CB indices: two for the state buffers, seen as a matmul operand and as an fp32 unpack-to-dest tile; its
# pages as (per Kt, fixed): pages = a * Kt + b).
DOUBLE = 2  # double-buffered: the reader fetches the next token (or unit) while compute runs
CB_PLAN = {
    "q": ((0,), (DOUBLE, 0)),
    "k": ((1,), (DOUBLE, 0)),
    "kc": ((2,), (DOUBLE, 0)),  # k as a column
    "v": ((3,), (0, DOUBLE)),
    "g": ((4,), (0, DOUBLE)),
    "beta": ((5,), (0, DOUBLE)),
    "h": ((6, 7), (DOUBLE, 0)),  # cb_h / cb_h32: the state at slot sel[b], from the reader
    "qc": ((8,), (DOUBLE, 0)),  # q as a column
    # cb_hn / cb_hn32: the state after the previous token, compute's own; 2 * Kt: the new state is packed while the old
    # one is still read
    "hn": ((9, 10), (DOUBLE, 0)),
    "sel": ((11,), (0, 1)),  # scratch page for sel (fp32 page size, 128 B used)
    "o": ((16,), (0, DOUBLE)),
    "h_out": ((17,), (DOUBLE, 0)),
    "decay_k": ((21,), (0, 1)),
    "decay_q": ((22,), (0, 1)),
    "inv_norm": ((23,), (0, 3)),  # rq, rk, rq * rk
    "kh": ((24,), (0, 1)),
    "qh": ((25,), (0, 1)),
    "qk": ((26,), (0, 1)),
    "decay": ((27,), (0, 1)),
    "beta_f": ((28,), (0, 1)),
    "bqk": ((29,), (0, 1)),
    "bdelta": ((30,), (0, 1)),
    "sqnorm": ((31,), (0, 2)),  # q . q, k . k
}
# The kernels' names of the second index of a two-index buffer.
SECOND_VIEW = {"h": "h32", "hn": "hn32"}
# Tiles compute copies or broadcasts into DST go there as fp32; the matmul operands cannot (gdn_decode's list + hn32).
UNPACK_TO_DEST_FP32 = (
    "v",
    "g",
    "beta",
    "h32",
    "hn32",
    "kh",
    "qh",
    "qk",
    "decay",
    "beta_f",
    "bqk",
    "sqnorm",
    "inv_norm",
    "decay_k",
    "decay_q",
)


def cb_indices():
    """{kernel CB name: index}: every index of CB_PLAN, the second view of a shared buffer under its own name."""
    out = {}
    for name, (indices, _) in CB_PLAN.items():
        out[name] = indices[0]
        if len(indices) > 1:
            out[SECOND_VIEW[name]] = indices[1]
    return out


def cb_pages(Kt, group=None):
    """{buffer name: pages} for Kt K-row tiles. group: the grouped kernels' most units per group (None: ungrouped):
    the state reads hold every unit's column (double-buffered), the state after the previous token one more than
    the group (each unit packs its new state while its old one is read), v the group's tiles (double-buffered)."""
    pages = {name: per_kt * Kt + fixed for name, (_, (per_kt, fixed)) in CB_PLAN.items()}
    if group is not None:
        pages["h"] = DOUBLE * group * Kt
        pages["hn"] = (group + 1) * Kt
        pages["v"] = DOUBLE * group
    return pages


def cb_bytes(Kt, group=None):
    """L1 bytes per core of every CB (fp32 pages)."""
    return sum(cb_pages(Kt, group).values()) * fp.TILE_BYTES[ttnn.float32]


def unit_groups(start, count, Vt):
    """The grouped kernels' split of a core's units [start, start + count): runs of units with the same (user, head)
    = u // Vt (unit_group_end in the kernels) -> [(first unit, units)]."""
    out, u, end = [], start, start + count
    while u < end:
        group_end = min(end, (u // Vt + 1) * Vt)
        out.append((u, group_end - u))
        u = group_end
    return out


def most_grouped(work, Vt):
    """The largest group of any core of work (fp.split_work's CoreWork list)."""
    return max((size for w in work for _, size in unit_groups(w.start, w.count, Vt)), default=1)


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def slot_page(slot, b, j, kt, vt, users, heads, Kt, Vt):
    """Where state tile (kt, vt) of user b, head j in prefix slot `slot` is: ("live", page) or ("ahead", page) - the
    page arithmetic of the reader and writer kernels."""
    if slot == 0:
        return "live", ((b * heads + j) * Kt + kt) * Vt + vt
    block_user = (slot - 1) * users + b
    return "ahead", ((block_user * heads + j) * Kt + kt) * Vt + vt


def unit_coords(u, heads, Vt):
    """Work unit u -> (user b, head j, V-column tile vt), as the kernels split it."""
    return u // (heads * Vt), (u // Vt) % heads, u % Vt


def input_head_tile(t, b, j, users, Ht):
    """The tile row of a token-major [rows, 1, H, *] input that holds head j of input t of user b."""
    return (t * users + b) * Ht + j // fp.TILE


def slot_count(live_shape, ahead_shape):
    """Prefix slots of a live state [B, H, K, V] and an ahead tensor [(S - 1) * B, H, K, V] (None: S = 1)."""
    users = live_shape[0]
    if ahead_shape is None:
        return 1
    if tuple(ahead_shape[1:]) != tuple(live_shape[1:]) or ahead_shape[0] % users:
        raise ValueError(f"ahead {tuple(ahead_shape)} is not whole slots of the live state {tuple(live_shape)}")
    return 1 + ahead_shape[0] // users


def check_shapes(q, k, v, beta, g, live, ahead, sel, tokens):
    """The operand shapes (tuples; ahead None for one slot) of gdn_verify -> (users, heads, K, V, slots); ValueError
    otherwise. q, k [tokens * B, 1, H, K], v [tokens * B, 1, H, V], beta, g [tokens * B, 1, H], live [B, H, K, V],
    sel [1, 1, 1, SEL_WIDTH]."""
    # ttnn.Shape indexes by int only (no slices): work on tuples.
    q, k, v, beta, g, live, sel = (tuple(s) for s in (q, k, v, beta, g, live, sel))
    ahead = None if ahead is None else tuple(ahead)
    users, heads, K, V = live
    rows = tokens * users
    if tokens < 1 or not 1 <= users <= SEL_WIDTH:
        raise ValueError(f"{tokens} tokens of {users} users (1 .. {SEL_WIDTH} users)")
    if K % fp.TILE or V % fp.TILE:
        raise ValueError(f"K {K} and V {V} must be whole tiles")
    expected = {
        "q": (rows, 1, heads, K),
        "k": (rows, 1, heads, K),
        "v": (rows, 1, heads, V),
        "beta": (rows, 1, heads),
        "g": (rows, 1, heads),
        "sel": (1, 1, 1, SEL_WIDTH),
    }
    for name, shape in zip(expected, (q, k, v, beta, g, sel)):
        if tuple(shape) != expected[name]:
            raise ValueError(f"{name} {tuple(shape)}, expected {expected[name]} ({tokens} tokens x {users} users)")
    slots = slot_count(live, ahead)
    if tokens > slots:
        raise ValueError(f"{tokens} tokens need {tokens} prefix slots, the state has {slots}")
    return users, heads, K, V, slots


def _check_tensors(fp32_tiles, sel):
    for name, t in fp32_tiles.items():
        if t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded():
            raise ValueError(f"gdn_verify: {name} must be fp32 TILE interleaved")
    if sel.dtype != ttnn.uint32 or sel.layout != ttnn.ROW_MAJOR_LAYOUT or sel.is_sharded():
        raise ValueError("gdn_verify: sel must be uint32 ROW_MAJOR interleaved")


def named_args(heads, Kt, Vt, users, tokens, slots, scale, eps, group=1):
    """The named compile-time args every kernel gets: the dims, the CB indices, scale and eps (fp32 bits), and the
    grouped kernels' most units per group (1 for the ungrouped ones, which do not read it)."""
    return {
        "group": group,
        **{f"cb_{name}": index for name, index in cb_indices().items()},
        "H": heads,
        "Ht": -(-heads // fp.TILE),
        "Kt": Kt,
        "Vt": Vt,
        "users": users,
        "tokens": tokens,
        "slots": slots,
        "buffers": DOUBLE,  # the reader zeroes the row / column CBs over this many buffers (review finding 5)
        "scale": f32_bits(scale),
        "eps": f32_bits(eps),
    }


def runtime_args(work, addresses, grouped=False):
    """Per core (reader, writer, compute) runtime args. addresses: {q, k, v, g, beta, live, ahead, sel, o}. The
    grouped compute also takes its first unit (it splits its units into groups as the reader and writer do)."""
    a = addresses
    reader = [a[n] for n in ("q", "k", "v", "g", "beta", "live", "ahead", "sel")]
    writer = [a[n] for n in ("o", "live", "ahead")]
    return (
        [(w.core, reader + [w.start, w.count]) for w in work],
        [(w.core, writer + [w.start, w.count]) for w in work],
        [(w.core, [w.start, w.count] if grouped else [w.count]) for w in work],
    )


def gdn_verify(q, k, v, beta, g, live, ahead, sel, tokens, scale, eps, memory_config=None, grouped=None):
    """One GDN recurrence over `tokens` inputs per user (see the module docstring). All fp32 TILE interleaved but sel
    (uint32 ROW_MAJOR [1, 1, 1, 32] per chip: user b's slot in element b); ahead None: one slot (tokens = 1).
    live and ahead are updated in place -> o [tokens * B, 1, H, V] fp32, token-major. grouped: the grouped kernels
    (default: grouped_default())."""
    grouped = grouped_default() if grouped is None else grouped
    users, heads, K, V, slots = check_shapes(
        q.shape,
        k.shape,
        v.shape,
        beta.shape,
        g.shape,
        live.shape,
        None if ahead is None else ahead.shape,
        sel.shape,
        tokens,
    )
    # One slot: the kernels never address the ahead tensor (sel < 1, t < 1); the live one stands in for it.
    ahead_or_live = live if ahead is None else ahead
    _check_tensors({"q": q, "k": k, "v": v, "beta": beta, "g": g, "live": live, "ahead": ahead_or_live}, sel)
    Kt, Vt = K // fp.TILE, V // fp.TILE
    mesh = q.device()
    grid = mesh.compute_with_storage_grid_size()
    work = fp.split_work(users * heads * Vt, grid)
    cores = fp.core_ranges(work, grid)
    o = ttnn.allocate_tensor_on_device(
        v.shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, memory_config or v.memory_config()
    )
    addresses = {
        name: t.buffer_address()
        for name, t in dict(q=q, k=k, v=v, g=g, beta=beta, live=live, ahead=ahead_or_live, sel=sel, o=o).items()
    }
    reader_args, writer_args, compute_args = runtime_args(work, addresses, grouped)
    group = most_grouped(work, Vt) if grouped else None
    named = named_args(heads, Kt, Vt, users, tokens, slots, scale, eps, group or 1)
    sources = GROUPED_KERNELS if grouped else KERNELS
    kernels = [
        fp.reader_kernel(
            sources["reader"],
            cores,
            sum((fp.accessor_args(t) for t in (q, k, v, g, beta, live, ahead_or_live, sel)), []),
            reader_args,
            named=named,
        ),
        fp.writer_kernel(
            sources["writer"],
            cores,
            sum((fp.accessor_args(t) for t in (o, live, ahead_or_live)), []),
            writer_args,
            named=named,
        ),
        fp.compute_kernel(
            sources["compute"],
            cores,
            compute_args,
            named=named,
            fp32_dest=True,
            unpack_to_dest_fp32=[cb_indices()[name] for name in UNPACK_TO_DEST_FP32],
        ),
    ]
    pages = cb_pages(Kt, group)
    cbs = [fp.shared_cb_descriptor(indices, ttnn.float32, pages[name], cores) for name, (indices, _) in CB_PLAN.items()]
    io = [q, k, v, beta, g, live] + ([] if ahead is None else [ahead]) + [sel, o]
    fp.run(io, kernels, cbs)
    o.update_tensor_topology(q.tensor_topology())  # generic_op leaves the allocation's default placement
    return o
