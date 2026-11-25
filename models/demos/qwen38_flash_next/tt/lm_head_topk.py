# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Top candidates kept inside the LM head (TEN-115 part 2), host reference.

Today a decode step's LM head (Qwen38FlashNextModel._logits_device: ttnn.linear, fp32 logits [1, 1, users, vocab / 4]
per chip, each chip of a mesh row one contiguous quarter of the 248,320 ids) is followed by separate ops: untilize,
argmax and gather per chip (_greedy_device), the row merge (host _greedy_host, or with TEN-111 on device:
_resolve_greedy_device), and for sampled steps typecast, pad to 65,536, a bf16 top-64, typecast, untilize and gather
(_candidates_device). The streamed LM head this module describes (after upstream gpt-oss fused_decode/terminal.py and
LinearStream out_mode 6 + LM_TOPK) keeps, while it streams the weights, each core's best K logits per user, then merges
the cores' lists per chip and the chips' lists along the row in the same program.

What it must produce, bit for bit, so the rest of the decode does not change:
- greedy: per chip and user the (index in the chip's part, fp32 value) of _greedy_device (what TEN-111's device merge
  takes), and the merged global id per user (what TEN-111 copies into DecodeTokenIds for the next step): the first
  index of the maximum, as torch.argmax of the full logits;
- candidates: per user the global ids and exact fp32 values of the best K of every chip (_candidates_host's
  [rows, users, chips, K] layout, tt/sampling.py merge_candidates), ordered by value then id.

The keys are exact: the order key of an fp32 value (order_key) is an integer that sorts as the value does (-0 and +0
equal; every NaN, of any sign or payload, one key below -inf's: a NaN logit is a candidate only after every other
logit, ties by the lower id as for any key; the kernels' key, kernels/lm_candidates_key.hpp, is the same rule), so
the selection compares the logits themselves, not a bf16 copy: no bf16 ties at the cut, and K = the largest served
top_k (32) per chip covers every user (today: a bf16 top-64 and the candidates_cover fallback to the full logits).
Exactness of the merge: a list's top K is contained in the union of the top K of its parts, for any split.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.sampling import MAX_CANDIDATE_TOP_K

TILE = 32
# The id of an empty list entry (a core with fewer than K columns): never wins, sorts after every real id.
NO_ID = 1 << 31
NO_KEY = -(1 << 33)
ABS_MASK = 0x7FFFFFFF
NEG_INF_KEY = -0x7F800000  # order_key(-inf): -(its magnitude bits)
# Every NaN's key: below -inf's, above NO_KEY (kernels: NAN_KEY, between their empty key and -inf's).
NAN_KEY = NEG_INF_KEY - 1


def order_key(values):
    """fp32 values -> int64 keys with the values' order (a > b iff key(a) > key(b), -0 == +0); every NaN (any sign,
    any payload) NAN_KEY, below -inf. The 32-bit key the kernels use (_u32_key) has the same order."""
    values = values.float()
    bits = (values + 0.0).view(torch.int32).to(torch.int64)  # + 0.0 turns -0 into +0
    keys = torch.where(bits < 0, -(bits & ABS_MASK), bits)
    return torch.where(torch.isnan(values), torch.full_like(keys, NAN_KEY), keys)


def stream_cores(part, banks=8, readers=1):
    """Column split of one chip's vocab part over the LM-head cores, as upstream LinearStream assigns columns: tiles of
    32 ids, C = ceil(tiles / banks) per DRAM bank (the last bank shorter), each bank's split evenly over `readers`
    cores -> [(first id, end id)] per core. Our part: 62,080 ids = 1,940 tiles -> C = 243 = 3^5, so readers in
    (1, 3, 9, 27)."""
    tiles = -(-part // TILE)
    c = -(-tiles // banks)
    assert c % readers == 0, f"{c} column tiles per bank do not split over {readers} readers"
    per = c // readers
    out = []
    for first in range(0, tiles, per):
        out.append((first * TILE, min((first + per) * TILE, part)))
    return out


def _top(keys, ids, k):
    """Each row's k best (key desc, id asc) of keys / ids [users, n] -> (keys, ids) [users, k], padded with empties."""
    users, n = keys.shape
    if n < k:
        keys = torch.cat([keys, torch.full((users, k - n), NO_KEY, dtype=torch.int64)], dim=1)
        ids = torch.cat([ids, torch.full((users, k - n), NO_ID, dtype=torch.int64)], dim=1)
    order = torch.argsort(ids, dim=1, stable=True)  # ids ascending, then a stable sort by key descending
    keys, ids = keys.gather(1, order), ids.gather(1, order)
    order = torch.argsort(keys, dim=1, descending=True, stable=True)[:, :k]
    return keys.gather(1, order), ids.gather(1, order)


def core_lists(logits, cores, k):
    """One chip's logits [users, part] and its cores' id ranges -> per core (keys, ids) [users, k]: each core's running
    top-k over its own columns (ids in the chip's part)."""
    keys = order_key(logits)
    ids = torch.arange(logits.shape[1]).expand_as(keys)
    return [_top(keys[:, a:b], ids[:, a:b], k) for a, b in cores]


def merge(lists, k, offsets=None):
    """Lists of (keys, ids) [users, k] -> their merged top-k (keys, ids); offsets: added to each list's ids (a chip's
    first global id)."""
    keys = torch.cat([kk for kk, _ in lists], dim=1)
    ids = torch.cat([ii + (0 if offsets is None else offsets[j]) for j, (_, ii) in enumerate(lists)], dim=1)
    return _top(keys, ids, k)


def streamed_row(logits, k=MAX_CANDIDATE_TOP_K, banks=8, readers=1):
    """One mesh row's step through the streamed LM head: logits [chips, users, part] fp32 (chip c: ids [c * part,
    (c + 1) * part)) -> dict:
      chip_greedy_idx / chip_greedy_val [chips, users]: _greedy_device's (index in the part, fp32 value) per chip;
      greedy [users]: the merged global id (TEN-111's next-step id);
      cand_ids / cand_vals [users, chips, k]: each chip's best k, global ids and exact values (_candidates_host)."""
    chips, users, part = logits.shape
    cores = stream_cores(part, banks, readers)
    per_chip = [merge(core_lists(logits[c], cores, k), k) for c in range(chips)]
    idx = torch.stack([ids[:, 0] for _, ids in per_chip])
    val = torch.stack([logits[c].gather(1, per_chip[c][1][:, :1])[:, 0] for c in range(chips)])
    _, best = merge(per_chip, 1, offsets=[c * part for c in range(chips)])
    cand_ids = torch.stack([ids + c * part for c, (_, ids) in enumerate(per_chip)], dim=1)
    flat = logits.permute(1, 0, 2).reshape(users, -1)
    return {
        "chip_greedy_idx": idx,
        "chip_greedy_val": val,
        "greedy": best[:, 0],
        "cand_ids": cand_ids,
        "cand_vals": flat.gather(1, cand_ids.reshape(users, -1)).reshape(users, chips, k),
    }


# ------------------------------------------------------------------------------- 2A: candidate program on the logits
# Two ttnn.generic_op programs (kernels/lm_candidates_scan.cpp, kernels/lm_candidates_merge.cpp) on the fp32 TILE
# logits of _logits_device, replacing _candidates_device's typecast, pad, bf16 top-k, typecast, untilize and gather
# (and, once wired into the step, _greedy_device's untilize, argmax and gather): the scan cores read only the users'
# rows of each column tile (2 x users x 64 bytes of a 4 KB tile) and keep their K best per user by order_key; one core
# merges.
# Exact: the same ids and fp32 bits as torch's stable top-k of each chip's part (tests/test_lm_head_topk.py on the
# emulation; tests/test_galaxy_lm_candidates.py on the Galaxy).

KERNEL_DIR = Path(__file__).parent / "kernels"
FACE = 16
U32_NO_ID = 0x80000000  # an empty list entry (kernels: NO_ID)
DEFAULT_SCAN_CORES = 60  # 1,940 column tiles -> 32-33 per core
TILES_PER_BATCH = 16


@dataclass
class CandidateArgs:
    """The two programs' flat arguments: scan_ct / merge_ct compile-time, scan_rt [first tile, tiles, list index] per
    scan core (contiguous, ascending ranges: list i holds lower columns than list i + 1)."""

    scan_ct: list
    scan_rt: list
    merge_ct: list
    scan_scratch: int
    merge_scratch: int


def candidate_args(users, width, k, n_cores=DEFAULT_SCAN_CORES, cb_index=0):
    """users: rows of the logits (<= 16), width: columns of the chip's part, k: candidates per user (a multiple of 16:
    64-byte aligned rows)."""
    assert 1 <= users <= FACE and k % FACE == 0 and k > 0, (users, k)
    tiles = -(-width // TILE)
    n = max(1, min(n_cores, tiles))
    rt, first = [], 0
    for i in range(n):
        count = tiles // n + (1 if i < tiles % n else 0)
        rt.append([first, count, i])
        first += count
    list_page = users * k * 8
    span = -(-users * FACE * 4 // 64) * 64
    return CandidateArgs(
        scan_ct=[users, k, width, TILES_PER_BATCH, cb_index, list_page],
        scan_rt=rt,
        merge_ct=[users, k, n, cb_index],
        scan_scratch=TILES_PER_BATCH * 2 * span + users * k * 4 + list_page,
        merge_scratch=list_page + users * k * 4 + list_page,
    )


def tile_pages(x):
    """[rows <= 32, width] fp32 -> its fp32 TILE pages as the device holds them: int64 bits [tiles, 1024], faces of
    16 x 16 in row-major order, zero padding."""
    rows, width = x.shape
    tiles = -(-width // TILE)
    full = torch.zeros(TILE, tiles * TILE, dtype=torch.float32)
    full[:rows, :width] = x
    bits = full.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    t = bits.reshape(2, FACE, tiles, 2, FACE).permute(2, 0, 3, 1, 4)  # [tile, face row, face col, r, c]
    return t.reshape(tiles, TILE * TILE)


U32_SIGN_BIT = 0x80000000
U32_MASK = 0xFFFFFFFF
POS_INF_BITS = 0x7F800000  # a magnitude above it is a NaN
U32_EMPTY_KEY = 0  # kernels: EMPTY_KEY, an empty list entry's key
U32_NAN_KEY = U32_EMPTY_KEY + 1  # kernels: NAN_KEY, below -inf's key 0x007FFFFF


def _u32_key(bits):
    """kernels/lm_candidates_key.hpp order_key on uint32 bit patterns (int64): every NaN U32_NAN_KEY."""
    is_nan = (bits & ABS_MASK) > POS_INF_BITS
    bits = torch.where(bits == U32_SIGN_BIT, torch.zeros_like(bits), bits)
    keys = torch.where(bits >= U32_SIGN_BIT, (~bits) & U32_MASK, bits | U32_SIGN_BIT)
    return torch.where(is_nan, torch.full_like(keys, U32_NAN_KEY), keys)


def _insert(keys, ids, bits, key, id_, value):
    """The kernels' insertion into a best-first list (python lists of length K): strictly above the K-th, after
    equal keys."""
    k = len(keys)
    if key <= keys[k - 1]:
        return False
    p = k - 1
    while p > 0 and keys[p - 1] < key:
        keys[p], ids[p], bits[p] = keys[p - 1], ids[p - 1], bits[p - 1]
        p -= 1
    keys[p], ids[p], bits[p] = key, id_, value
    return True


def emulate_scan(args, pages):
    """lm_candidates_scan.cpp on one chip's logits pages (tile_pages) -> lists [n_lists][users] of (ids, bits)."""
    users, k, width = args.scan_ct[:3]
    keys_all, bits_all = _u32_key(pages).tolist(), pages.tolist()
    lists = []
    for first, count, index in args.scan_rt:
        assert index == len(lists)
        out = []
        for r in range(users):
            keys, ids, bits = [U32_EMPTY_KEY] * k, [U32_NO_ID] * k, [0] * k
            for t in range(first, first + count):
                for c in range(TILE):
                    col = t * TILE + c
                    if col >= width:
                        break
                    at = ((r // FACE) * 2 + c // FACE) * FACE * FACE + (r % FACE) * FACE + c % FACE
                    _insert(keys, ids, bits, keys_all[t][at], col, bits_all[t][at])
            out.append((ids, bits))
        lists.append(out)
    return lists


def emulate_merge(args, lists):
    """lm_candidates_merge.cpp -> (idx [users, k] int64 columns, bits [users, k] int64 fp32 patterns)."""
    users, k, n = args.merge_ct[:3]
    assert len(lists) == n
    idx, val = [], []
    for u in range(users):
        keys, ids, bits = [U32_EMPTY_KEY] * k, [U32_NO_ID] * k, [0] * k
        for lst in lists:
            for id_, v in zip(*lst[u]):
                if id_ == U32_NO_ID or not _insert(keys, ids, bits, int(_u32_key(torch.tensor(v))), id_, v):
                    break
        idx.append(ids)
        val.append(bits)
    return torch.tensor(idx, dtype=torch.int64), torch.tensor(val, dtype=torch.int64)


def bits_to_f32(bits):
    return ((bits + 0x80000000) % (1 << 32) - 0x80000000).to(torch.int32).view(torch.float32)


class LMCandidatesOp:
    """2A on device: logits (fp32 TILE [1, 1, users, part] per chip, DRAM interleaved, _logits_device) -> (idx uint32
    [1, 1, users, K], val fp32 [1, 1, users, K], greedy idx uint32 [1, 1, users, 1], greedy val fp32 [1, 1, users, 1]),
    ROW_MAJOR DRAM, new tensors the caller owns: the formats _candidates_device and _greedy_device return (indices in
    the chip's part; _candidates_host adds the part offsets and the host merges the row, sampling.merge_candidates).
    Device ops only (a trace may capture them); programs cache on their compile-time args (addresses: runtime args)."""

    def __init__(self, mesh, users, width, k, n_cores=DEFAULT_SCAN_CORES):
        self.mesh, self.users, self.width, self.k = mesh, users, width, k
        grid = mesh.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
        self.args = candidate_args(users, width, k, min(n_cores, len(cores) - 1))
        self.scan_cores = cores[: len(self.args.scan_rt)]
        self.merge_core = cores[len(self.args.scan_rt)]

    @staticmethod
    def _program(kernel, cores, ct, rt_per_core, common, scratch):
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        rt = ttnn.RuntimeArgs()
        for c, args in zip(cores, rt_per_core):
            rt[c.x][c.y] = args
        k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / kernel),
            core_ranges=core_set,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        cb = ttnn.CBDescriptor(
            total_size=scratch,
            core_ranges=core_set,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=scratch)],
        )
        return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])

    def __call__(self, logits):
        users, k, a = self.users, self.k, self.args
        assert tuple(logits.shape)[-2:] == (users, self.width) and logits.dtype == ttnn.float32, logits.shape
        assert logits.layout == ttnn.TILE_LAYOUT and not logits.is_sharded(), "fp32 TILE DRAM interleaved logits"
        assert logits.memory_config().buffer_type == ttnn.BufferType.DRAM, "DRAM logits"
        dram, RMl = ttnn.DRAM_MEMORY_CONFIG, ttnn.ROW_MAJOR_LAYOUT

        def empty(shape, dtype):
            return ttnn.empty(shape, dtype=dtype, layout=RMl, device=self.mesh, memory_config=dram)

        lists = empty([1, 1, len(a.scan_rt), users * k * 2], ttnn.uint32)
        outs = (
            empty([1, 1, users, k], ttnn.uint32),
            empty([1, 1, users, k], ttnn.float32),
            empty([1, 1, users, 1], ttnn.uint32),
            empty([1, 1, users, 1], ttnn.float32),
        )
        scan = self._program(
            "lm_candidates_scan.cpp",
            self.scan_cores,
            a.scan_ct,
            a.scan_rt,
            [logits.buffer_address(), lists.buffer_address()],
            a.scan_scratch,
        )
        ttnn.generic_op([logits, lists], scan)
        merge = self._program(
            "lm_candidates_merge.cpp",
            [self.merge_core],
            a.merge_ct,
            [[]],
            [lists.buffer_address()] + [t.buffer_address() for t in outs],
            a.merge_scratch,
        )
        ttnn.generic_op([lists, *outs], merge)
        ttnn.deallocate(lists)
        return outs
