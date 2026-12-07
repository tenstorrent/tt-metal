# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1 (``QWEN4_QSA_ONE_INDEX``) kernel / host VARIANTS for the sim and silicon rungs: deliberately BROKEN or timing-PERTURBED copies of the index_tail kernels (audit
``audits/qsa_one_index_audit.md`` sections 5-7: ttsim is blind to NoC timing, so the timing mutants only mean something on silicon).  Nothing here touches the repo kernels:
the edited copies are written to a scratch dir (quoted includes rewritten to absolute paths), ``qsa_q4.INDEX_TAIL`` / ``qsa_block.INDEX_TAIL`` / ``qsa_block._INDEX_TAIL_CBS`` are
patched for the duration and ``apply(...)`` returns the function that restores them.

Name syntax: ``a+b+c@N`` = variants a, b, c together, every delay of N loop iterations (default 1500, about 5 us; ``K1_DELAY(n)`` = n x (volatile loop + nop) on the RISC it sits in).
STRUCTURAL mutants (the sim catches them; expect DETECTED = differs / hang / build error): ``reread`` (the lane > 0 ring re-read from DRAM), ``nopatch_lane1`` (lane i > 0 does not
patch its key row), ``lane_off_by_one_count`` (rope reader one lane short: hang), ``ring3`` / ``ring5`` / ``ring8`` (cb_ring page count: the host guard raises), ``cb26_3`` (rope key CB 3 pages: the guard raises).
TIMING variants (correct protocol, expect EQUAL on silicon and on the sim): ``dly_reader_push``, ``dly_compute_pop``, ``dly_writer_pre_ring``, ``dly_writer_ring`` (between the ring write issue and its barrier),
``dly_writer_cache``, ``dly_writer_handoff``, ``dly_rope_handoff``, ``dly_rope_compute``; ``dly_all`` = every one of them.
TIMING mutants (a protocol step removed; ttsim does NOT catch them, silicon may: the informative cells, run them LAST, in their own process, hang-capable): ``wb_nobarrier`` (no write barrier between the ring
write-back and the cb_ringw pop), ``cache_nobarrier`` (none before the cb_nk pop), ``ringw_pop_early`` (cb_ringw popped before the write-back), ``no_rope_ready_wait`` (lane i > 0 handed off without waiting
for room), ``key_wait_off_by_one`` (the rope reader waits one hand-off early).  Combine with delays, e.g. ``no_rope_ready_wait+dly_rope_compute@3000``, ``wb_nobarrier+dly_writer_ring@300``.
"""

import re
import tempfile
from pathlib import Path

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import qsa_q4

qb = qsa_q4.qb
KD = Path(__file__).resolve().parents[3] / "ttnn/fused/qsa_q4/kernels"
QBK = KD.parent.parent / "qsa_block/kernels"
SRC = dict(  # variant kernel key -> (module dict, key, original file)
    reader_norm=(qsa_q4.INDEX_TAIL, "reader_norm", KD / "index_tail_reader_norm.cpp"),
    writer_norm=(qsa_q4.INDEX_TAIL, "writer_norm", KD / "index_tail_writer_norm.cpp"),
    writer_rope=(qsa_q4.INDEX_TAIL, "writer_rope", KD / "index_tail_writer_rope.cpp"),
    compute_norm=(qb.INDEX_TAIL, "compute_norm", QBK / "index_tail_compute_norm.cpp"),
    reader_rope=(qb.INDEX_TAIL, "reader_rope", QBK / "index_tail_reader_rope.cpp"),
    compute_rope=(qb.INDEX_TAIL, "compute_rope", QBK / "index_tail_compute_rope.cpp"),
)
DELAY_MACRO = '#define K1_DELAY(n) do { for (volatile uint32_t k1d_ = 0; k1d_ < (n); ++k1d_) { asm volatile("nop"); } } while (0)\n'

# the marker lines (each must occur exactly once in the file it is applied to: a drifted kernel fails loudly)
W_RINGW_WAIT = "        CircularBuffer(cb_ringw).wait_front(head_tiles);\n"
W_RING_BARRIER = (
    "            noc.async_write_barrier();\n        }\n        CircularBuffer(cb_ringw).pop_front(head_tiles);"
)
W_CACHE_BARRIER = (
    "            noc.async_write_barrier();\n        }\n        CircularBuffer(cb_nk).pop_front(head_tiles);"
)
W_RING_WRITES_END = (
    "                    {.page_id = ring_user * head_tiles + c});\n            }\n"  # end of the ring write-back loop
)
W_CACHE_WRITES_END = (
    "                        {.page_id = tile_row * head_tiles + c, .offset_bytes = chunk_offset(row & 31, half)});\n"
    "                }\n            }\n"
)  # end of the compressed-cache half-row write loops
W_ROPE_READY = "            rope_ready.wait_min(i + 1);"
W_HANDOFF_UP = "            key_handoff.up(noc, peer_x, peer_y, 1);"
R_RING_PUSH = "        CircularBuffer(cb_ring).push_back(head_tiles);"
RR_KEY_WAIT = "        key_handoff.wait_min(i + 1);"
CN_POP = "        CircularBuffer(cb_ring).pop_front(head_tiles);"
CR_ROPE = (
    "        rope64_rows<cb_in_k, cb_rot_k, cb_bcos, cb_bsin, cb_scalar, cb_rot_neg, cb_xcos, cb_rsin, cb_out_k>(1);"
)
dly = lambda n: f"        K1_DELAY({n});\n"  # noqa: E731


def _delays(n):
    """name -> {kernel key: [(old, new)]}: ONE delay each (correct protocol)."""
    return {
        "dly_reader_push": {"reader_norm": [(R_RING_PUSH, dly(n) + R_RING_PUSH)]},
        "dly_compute_pop": {"compute_norm": [(CN_POP, dly(n) + CN_POP)]},
        "dly_writer_pre_ring": {"writer_norm": [(W_RINGW_WAIT, W_RINGW_WAIT + dly(n))]},
        "dly_writer_ring": {"writer_norm": [(W_RING_WRITES_END, W_RING_WRITES_END + dly(n))]},
        "dly_writer_cache": {"writer_norm": [(W_CACHE_WRITES_END, W_CACHE_WRITES_END + dly(n))]},
        "dly_writer_handoff": {"writer_norm": [(W_HANDOFF_UP, dly(n) + W_HANDOFF_UP)]},
        "dly_rope_handoff": {"reader_rope": [(RR_KEY_WAIT, dly(n) + RR_KEY_WAIT)]},
        "dly_rope_compute": {"compute_rope": [(CR_ROPE, dly(n) + CR_ROPE)]},
    }


def _edits(n):
    e = _delays(n)
    e["dly_all"] = None  # expanded in parse()
    e.update(
        reread={"reader_norm": [("if (i == 0) {  // lane i > 0", "if (true) {  // lane i > 0")]},
        nopatch_lane1={
            "reader_norm": [
                (
                    "        for (uint32_t c = 0; c < head_tiles; ++c) {\n            copy_tile_row(",
                    "        for (uint32_t c = 0; c < (i == 0 ? head_tiles : 0); ++c) {\n            copy_tile_row(",
                )
            ]
        },
        lane_off_by_one_count={
            "reader_rope": [
                (
                    "const uint32_t lane_count = get_arg_val<uint32_t>(8);",
                    "const uint32_t lane_count = get_arg_val<uint32_t>(8) > 1 ? get_arg_val<uint32_t>(8) - 1 : get_arg_val<uint32_t>(8);",
                )
            ]
        },
        wb_nobarrier={
            "writer_norm": [(W_RING_BARRIER, W_RING_BARRIER.replace("            noc.async_write_barrier();\n", "", 1))]
        },
        cache_nobarrier={
            "writer_norm": [
                (W_CACHE_BARRIER, W_CACHE_BARRIER.replace("            noc.async_write_barrier();\n", "", 1))
            ]
        },
        ringw_pop_early={
            "writer_norm": [(W_RINGW_WAIT, W_RINGW_WAIT + "        CircularBuffer(cb_ringw).pop_front(head_tiles);\n")]
        },
        no_rope_ready_wait={"writer_norm": [(W_ROPE_READY, "            if (i == 0) rope_ready.wait_min(1);")]},
        key_wait_off_by_one={"reader_rope": [(RR_KEY_WAIT, "        key_handoff.wait_min(i);")]},
    )
    return e


HOST = {
    "ring3": (10, 3),
    "ring5": (10, 5),
    "ring8": (10, 8),
    "cb26_3": (26, 3),
}  # host mutants: (CB index, pages) in _INDEX_TAIL_CBS
NAMES = sorted({*_edits(1), *HOST} - {"dly_all"}) + ["dly_all"]


def parse(spec):
    """``a+b@N`` -> (list of variant names, delay iterations)."""
    body, _, n = spec.partition("@")
    names = [x for x in body.split("+") if x]
    if "dly_all" in names:
        names = [x for x in names if x != "dly_all"] + [k for k in _delays(1)]
    unknown = [x for x in names if x not in _edits(1) and x not in HOST]
    if unknown or not names:
        raise ValueError(f"unknown K1 variant {unknown or spec!r}; known: {', '.join(NAMES)}")
    return names, int(n) if n else 1500


def _absolutize(text, orig_dir):
    """Quoted includes that exist relative to the original kernel's directory -> absolute paths (the scratch copy lives elsewhere)."""

    def fix(m):
        target = (Path(orig_dir) / m.group(1)).resolve()
        return f'#include "{target}"' if target.is_file() else m.group(0)

    return re.sub(r'#include "([^"]+)"', fix, text)


def apply(spec):
    """Install the variant ``spec``; returns the function that restores everything (call it in a ``finally``)."""
    names, n = parse(spec)
    table = _edits(n)
    per_kernel = {}
    for name in names:
        for key, edits in (table.get(name) or {}).items():
            per_kernel.setdefault(key, []).extend(edits)
    saved = {key: SRC[key][0][SRC[key][1]] for key in per_kernel}
    saved_cbs = qb._INDEX_TAIL_CBS
    scratch = tempfile.mkdtemp(prefix="k1_variant_")
    for key, edits in per_kernel.items():
        mod, mkey, orig = SRC[key]
        text = Path(orig).read_text()
        for old, new in edits:
            assert text.count(old) == 1, (spec, key, old, text.count(old))
            text = text.replace(old, new)
        text = DELAY_MACRO + _absolutize(text, Path(orig).parent)
        path = Path(scratch) / f"{key}_{'_'.join(names)}.cpp"
        path.write_text(text)
        mod[mkey] = str(path)
    for name in names:
        if name in HOST:
            index, pages = HOST[name]
            qb._INDEX_TAIL_CBS = tuple((i, dt, pages if i == index else p) for i, dt, p in qb._INDEX_TAIL_CBS)

    def restore():
        for key, src in saved.items():
            SRC[key][0][SRC[key][1]] = src
        qb._INDEX_TAIL_CBS = saved_cbs

    return restore
