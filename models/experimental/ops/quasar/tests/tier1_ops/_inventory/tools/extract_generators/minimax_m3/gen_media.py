# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import math
from lib import *

P = "models/demos/minimax_m3/"
U = P + "tests/unit/test_media_splice_vs_ref.py"
PE = P + "tt/parallel_embedding.py"
SPL = "models/demos/common/prefill/media/splice.py"
CHUNK = 128


def nth(h):
    return math.ceil(int(h * 1.25) / 32) * 32


def theight(rows):
    h = 32
    while h < rows:
        h = nth(h)
    return h


def positions(start, sp, cl):
    cg = sp * cl
    boundary = (start // cl) % sp
    out = []
    for chip in range(sp):
        first = (start // cg + (1 if chip < boundary else 0)) * cl + (start % cl if chip == boundary else 0)
        out.append([((first + i) // cl) * cg + chip * cl + (first + i) % cl for i in range(cl)])
    return out


def plan_height(refs, chunks, sp, cl, by_pos):
    """refs: (chunk_index, s, e); chunks: (start, end). Returns table height or None when no refs."""
    if not refs:
        return None
    pos = [positions(c[0], sp, cl) for c in chunks]
    # flatten chip-major: row r = concat over chunks
    rows = [sum((pos[k][r] for k in range(len(chunks))), []) for r in range(sp)]
    chunk_of = [sum(([k] * cl for k in range(len(chunks))), []) for r in range(sp)]
    flats = []
    for ci, s, e in refs:
        lo, hi = max(s, chunks[ci][0]), min(e, chunks[ci][1])
        for r in range(sp):
            for j, p in enumerate(rows[r]):
                if chunk_of[r][j] == ci and lo <= p < hi:
                    flats.append(r)
    n = len(flats)
    if n == 0:
        return 32
    if by_pos:
        mx = max(flats.count(r) for r in range(sp))
    else:
        mx = max(1, math.ceil(n / sp))
    return theight(mx + 1)


def emb_forward(reached, mesh, skus, s_total, shard2d, sharded_res, heights, vocab=1024, hidden=256, note=""):
    sp, tp = mesh
    s_loc = s_total // sp
    hl = hidden // tp
    kw = dict(mesh=mesh, skus=skus)
    mode = "2D vocab-sharded" if shard2d else "1D by-position"
    if shard2d:
        vl = vocab // sp
        rec(
            "ttnn.reshape",
            PE + ":211",
            reached,
            [RM([1, 1, s_loc], "UINT32"), L([1, 1, 1, s_loc])],
            {},
            [RM([1, 1, 1, s_loc], "UINT32")],
            notes=f"{mode} embedding: tokens -> 4D" + note,
            **kw,
        )
        if sp > 1:
            rec(
                "ttnn.experimental.all_gather_async",
                P + "config.py:144",
                reached,
                [RM([1, 1, 1, s_loc], "UINT32")],
                {
                    "dim": L(3),
                    "cluster_axis": L(0),
                    "topology": L("Linear"),
                    "num_links": L(2),
                    "memory_config": M(),
                    "multi_device_global_semaphore": L("ccl_manager.ag_ping_pong"),
                    "barrier_semaphore": L("ccl_manager.barrier"),
                },
                [RM([1, 1, 1, s_total], "UINT32")],
                ccl={"cluster_axis": 0, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": sp},
                notes="2D embedding SP token all-gather (PE:213 -> MeshConfig.allgather)" + note,
                **kw,
            )
        rec(
            "ttnn.typecast",
            PE + ":220",
            reached,
            [RM([1, 1, 1, s_total], "UINT32"), D("FLOAT32")],
            {},
            [RM([1, 1, 1, s_total], "FLOAT32")],
            **kw,
        )
        rec(
            "ttnn.subtract",
            PE + ":220",
            reached,
            [RM([1, 1, 1, s_total], "FLOAT32"), RM([1, 1, 1, 1], "FLOAT32")],
            {},
            [RM([1, 1, 1, s_total], "FLOAT32")],
            notes="token - (r*vocab_local - 1); vocab_start per-SP-row fp32 scalar",
            **kw,
        )
        rec(
            "ttnn.maximum",
            PE + ":221",
            reached,
            [RM([1, 1, 1, s_total], "FLOAT32"), L(0.0)],
            {},
            [RM([1, 1, 1, s_total], "FLOAT32")],
            **kw,
        )
        rec(
            "ttnn.minimum",
            PE + ":221",
            reached,
            [RM([1, 1, 1, s_total], "FLOAT32"), L(float(vl + 1))],
            {},
            [RM([1, 1, 1, s_total], "FLOAT32")],
            **kw,
        )
        rec(
            "ttnn.typecast",
            PE + ":222",
            reached,
            [RM([1, 1, 1, s_total], "FLOAT32"), D("UINT32")],
            {},
            [RM([1, 1, 1, s_total], "UINT32")],
            **kw,
        )
        rec(
            "ttnn.reshape",
            PE + ":222",
            reached,
            [RM([1, 1, 1, s_total], "UINT32"), L([1, 1, s_total])],
            {},
            [RM([1, 1, s_total], "UINT32")],
            **kw,
        )
        rec(
            "ttnn.embedding",
            PE + ":225",
            reached,
            [RM([1, 1, s_total], "UINT32"), RM([vl + 2, hl])],
            {"layout": LAY("TILE"), "dtype": D("BFLOAT16")},
            [T([1, 1, s_total, hl])],
            conf="inferred",
            notes="sentinel-padded vocab shard [vocab/sp+2, hidden/tp] RM; output assumed 4D (no unsqueeze_to_4D)"
            + note,
            **kw,
        )
        lk, emb_rows, isimg = s_total, s_total, [1, 1, s_total, 1]
    else:
        rec(
            "ttnn.embedding",
            PE + ":189",
            reached,
            [RM([1, 1, s_loc], "UINT32"), RM([vocab, hl])],
            {"layout": LAY("TILE"), "dtype": D("BFLOAT16")},
            [T([1, 1, s_loc, hl])],
            conf="inferred",
            notes="1D embedding (hidden sharded on TP); output assumed 4D" + note,
            **kw,
        )
        lk, emb_rows, isimg = s_loc, s_loc, [1, 1, s_loc, 1]
    for h in sorted(heights):
        rec(
            "ttnn.embedding",
            SPL + ":194",
            reached,
            [RM([1, 1, lk], "UINT32"), RM([1, h, hl])],
            {"layout": LAY("TILE"), "dtype": D("BFLOAT16")},
            [T([1, 1, lk, hl])],
            conf="inferred",
            notes=f"splice_media image-row gather; media table height {h} (table_height ladder; MediaSpliceBuffers)"
            + note,
            **kw,
        )
    if heights:
        rec(
            "ttnn.to_layout",
            SPL + ":197",
            reached,
            [RM(isimg, "UINT32"), LAY("TILE")],
            {},
            [T(isimg, "UINT32")],
            notes="is_img mask to TILE for where" + note,
            **kw,
        )
        rec(
            "ttnn.where",
            SPL + ":198",
            reached,
            [T(isimg, "UINT32"), T([1, 1, emb_rows, hl]), T([1, 1, emb_rows, hl])],
            {},
            [T([1, 1, emb_rows, hl])],
            conf="inferred",
            notes="broadcast [..,1] condition over hidden" + note,
            **kw,
        )
    if shard2d and sp > 1:
        rec(
            "ttnn.experimental.reduce_scatter_minimal_async",
            P + "config.py:164",
            reached,
            [T([1, 1, s_total, hl])],
            {
                "dim": L(2),
                "cluster_axis": L(0),
                "topology": L("Linear"),
                "num_links": L(2),
                "memory_config": M(),
                "multi_device_global_semaphore": L("ccl_manager.rs_ping_pong"),
                "barrier_semaphore": L("ccl_manager.barrier"),
            },
            [T([1, 1, s_loc, hl])],
            ccl={"cluster_axis": 0, "topology": "Linear", "num_links": 2, "dim": 2, "ring_size": sp},
            notes="2D embedding SP reduce-scatter on seq (PE:236)" + note,
            **kw,
        )
    if tp > 1 and not sharded_res:
        rec(
            "ttnn.experimental.all_gather_async",
            P + "config.py:144",
            reached,
            [T([1, 1, s_loc, hl])],
            {
                "dim": L(3),
                "cluster_axis": L(1),
                "topology": L("Linear"),
                "num_links": L(2),
                "memory_config": M(),
                "multi_device_global_semaphore": L("ccl_manager.ag_ping_pong"),
                "barrier_semaphore": L("ccl_manager.barrier"),
            },
            [T([1, 1, s_loc, hidden])],
            ccl={"cluster_axis": 1, "topology": "Linear", "num_links": 2, "dim": 3, "ring_size": tp},
            notes="embedding closing TP all-gather (replicated residual, M3_SHARDED_RESIDUAL=0)" + note,
            **kw,
        )


def pad_rec(reached, mesh, skus, vocab=1024, hidden=256):
    sp, tp = mesh
    rec(
        "ttnn.pad",
        PE + ":172",
        reached,
        [RM([vocab // sp, hidden // tp]), L([(1, 1), (0, 0)])],
        {"value": L(0.0)},
        [RM([vocab // sp + 2, hidden // tp])],
        mesh=mesh,
        skus=skus,
        phase="setup",
        conf="inferred",
        notes="2D embedding: sentinel zero rows on each vocab shard at load",
    )


def run(mesh, skus, tag):
    sp, tp = mesh
    cl = CHUNK // sp
    LAYOUTS = {
        "one_image": (128, [(10, 40)], 0),
        "several_images": (128, [(3, 20), (40, 30), (100, 12)], 0),
        "image_across_chunks": (384, [(100, 200)], 0),
        "resume_mid_image": (384, [(64, 200)], 128),
        "text_only": (256, [], 0),
    }
    res_vals = [("tp_sharded", True), ("replicated", False)]
    for vid, s2d in (("vocab_sharded_2d", True), ("by_position_1d", False)):
        for rid, sres in res_vals:
            for lid, (seq, lay, first) in LAYOUTS.items():
                reached = [U + f"::test_post_splice_embeddings[{lid}-{vid}-{rid}-{tag}]"]
                hs = set()
                for start in range(first, seq, CHUNK):
                    end = min(start + CHUNK, seq)
                    refs = [(0, s, s + n) for s, n in lay if s < end and s + n > start]
                    h = plan_height(refs, [(start, end)], sp, cl, not s2d)
                    if h:
                        hs.add(h)
                if s2d:
                    pad_rec(reached, mesh, skus)
                emb_forward(reached, mesh, skus, CHUNK, s2d, sres if tp > 1 else True, hs)
        # packed forward: 2 chunks
        reached = [U + f"::test_packed_forward[{vid}-{tag}]"]
        h = plan_height([(0, 10, 50), (1, CHUNK + 100, CHUNK + 128)], [(0, CHUNK), (CHUNK, 2 * CHUNK)], sp, cl, not s2d)
        if s2d:
            pad_rec(reached, mesh, skus)
        emb_forward(reached, mesh, skus, 2 * CHUNK, s2d, True, {h})
        # same bucket
        reached = [U + f"::test_same_bucket_compiles_once[{vid}-{tag}]"]
        hs = {
            plan_height([(0, 10, 20)], [(0, CHUNK)], sp, cl, not s2d),
            plan_height([(0, 10, 22), (0, 40, 48)], [(0, CHUNK)], sp, cl, not s2d),
        }
        if s2d:
            pad_rec(reached, mesh, skus)
        emb_forward(reached, mesh, skus, CHUNK, s2d, True, hs)
        # warm media: chunk 2048
        reached = [U + f"::test_warm_media_leaves_nothing_to_compile[{vid}-{tag}]"]
        ch = 2048
        per_chunk = ch // sp if not s2d else ch
        hs = set()
        height, below = 32, 0
        while (n := max(1, below if not s2d else sp * below)) <= per_chunk:
            hs.add(height)
            height, below = nth(height), height
        for nimg in [1, 50, 300, 1000, ch - 7]:
            hs.add(plan_height([(0, 7, 7 + nimg)], [(0, ch)], sp, ch // sp, not s2d))
        if s2d:
            pad_rec(reached, mesh, skus)
        emb_forward(reached, mesh, skus, ch, s2d, True, hs, note="; chunk 2048 warm-up ladder + served sizes")
        # fixed height
        reached = [U + f"::test_fixed_height_buffers_stay_put[{vid}-{tag}]"]
        fh = math.ceil((CHUNK // sp + 1) / 32) * 32
        if s2d:
            pad_rec(reached, mesh, skus)
        emb_forward(
            reached,
            mesh,
            skus,
            CHUNK,
            s2d,
            True,
            {fh},
            note="; fixed_height table, forward also trace-captured/replayed",
        )
        out_rows = CHUNK // sp
        rec(
            "ttnn.unsqueeze_to_4D",
            U + ":378",
            reached,
            [T([1, 1, out_rows, 256 // tp])],
            {},
            [T([1, 1, out_rows, 256 // tp])],
            mesh=mesh,
            skus=skus,
            notes="forward lambda wraps the embedding output (already 4D)",
        )


run((1, 1), ("bh_p150",), "1x1")
run((8, 4), ("bh_galaxy",), "8x4")
