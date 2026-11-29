# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A torch stand-in for the ttnn ops of tt/slot_attention.py's decode and verify paths, on one mesh row of COLS chips
(one user per chip), so the real Qwen38SlotAttention / SlotQSAIndexer code runs on the host (tests/
test_attention_verify_slots.py).

Every tensor is a Dist: data [COLS, *per-chip shape]; ops act per chip, mesh_partition / all_gather across chips. The
device-only pieces the code calls through its own methods are torch stand-ins with the same shapes and semantics: the
projections (_qkv, _wo_proj, the indexer's _project), the head split / concat (_make_heads_decode,
_concat_heads_decode), the partial RoPE (rope_tp's apply_partial_rope_decode / _prefill, patched in the modules), the KV
cache (write_at at a per-chip row, SKIP: none; attend: softmax over each query row's index rows). Everything else
(QSA block sums, stores, index rows, norms, gate, prefix slots, row bookkeeping) is the real code.

Row-wise ops (norms, matmuls, attention) are computed one row at a time, so a row's result does not depend on how many
rows are in the tensor: the comparisons of n-row passes with n one-row steps can be bitwise (torch.equal), which is
what the device is expected to give too (rows <= 32 are one tile row) and the Galaxy stages check.
"""

from types import SimpleNamespace

import torch

import ttnn as device_ttnn  # the real module: program configs the code builds (tt/matmul_configs.py) are its objects
from models.demos.qwen38_flash_next.tt.qsa_indexer import SENTINEL, IndexerConfig, head_sum_rows
from models.demos.qwen38_flash_next.tt.slot_attention import (
    SLOT_ATTENTION_OPTS,
    QSADecodeInputs,
    Qwen38SlotAttention,
    SlotQSAIndexer,
)
from models.demos.qwen38_flash_next.tt.slots import SKIP

COLS = 4  # users (chips) of the mesh row
DIM = 16  # residual width
NH, NKV, HD = 4, 2, 8  # query heads, KV heads, head dim (the device: 24, 2, 256)
NHI, HDI = 2, 8  # indexer query heads and head dim (the device: 4 x 128)
ROPE_DIM = 4  # rotated leading dims of each head (the device: 64)
RATIO = 4  # QSA block size (the model's)
BUDGET = 40  # tokens kept above the budget: block_topk = 10 blocks, dense_rows = 43 (the device: 2048)
MAX_SEQ = 128  # KV rows per chip
U32 = 0xFFFFFFFF


class Dist:
    """A tensor on the COLS chips of one mesh row: data [COLS, *shape]; .shape is the per-chip shape (as ttnn's);
    layout: "tile" (default) or "rm" (to_layout sets it; reshape, slice, concat, gathers keep it), for the layout
    fallbacks TorchTT counts."""

    def __init__(self, data, layout="tile"):
        self.data = data
        self.layout = layout

    @property
    def shape(self):
        return tuple(self.data.shape[1:])

    @property
    def dtype(self):
        return TorchTT.float32 if self.data.is_floating_point() else TorchTT.uint32


def _d(dim):
    """A per-chip dim -> the dim of Dist.data."""
    return dim + 1 if dim >= 0 else dim


def _rowwise(fn, x, *rest):
    """fn over each last-dim row of x (rest: per-row arguments of the same leading shape), stacked back."""
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    others = [r.expand(*lead, r.shape[-1]).reshape(-1, r.shape[-1]) for r in rest]
    rows = [fn(flat[i], *(o[i] for o in others)) for i in range(flat.shape[0])]
    out = torch.stack(rows) if rows else flat.new_zeros(0, 0)
    return out.reshape(*lead, out.shape[-1])


class TorchTT:
    """The ttnn calls of the attention block on Dist tensors. ops counts the device ops (a reshape is a view on the
    device: not counted); a deallocated tensor is marked, and no op may read it after."""

    float32, bfloat16, uint32, int32 = "float32", "bfloat16", "uint32", "int32"
    TILE_LAYOUT, ROW_MAJOR_LAYOUT = "tile", "rm"
    DRAM_MEMORY_CONFIG, L1_MEMORY_CONFIG = "dram", "l1"
    TILE_SIZE = 32
    UnaryOpType = SimpleNamespace(SIGMOID="sigmoid")

    def __init__(self):
        self.ops = 0
        self.counts = {}
        self.cache_writes = []  # paged_update_cache calls: (users, share_cache)
        self.experimental = SimpleNamespace(
            paged_update_cache=self.paged_update_cache, topk_large_indices=self.topk_large_indices
        )

    def _op(self, name, *inputs):
        for x in inputs:
            if isinstance(x, Dist):
                assert not getattr(x, "freed", False), f"{name} reads a freed tensor"
        self.ops += 1
        self.counts[name] = self.counts.get(name, 0) + 1

    @staticmethod
    def _v(x):
        return x.data if isinstance(x, Dist) else x

    # ---- element-wise
    def typecast(self, x, dtype, **_):
        self._op("typecast", x)
        floating = dtype in (self.float32, self.bfloat16)
        return Dist(x.data.to(torch.float32 if floating else torch.int64).clone())

    def multiply(self, a, b, memory_config=None, input_tensor_b_activations=None, **_):
        self._op("multiply", a, b)
        bv = self._v(b)
        if input_tensor_b_activations:
            assert input_tensor_b_activations == [self.UnaryOpType.SIGMOID]
            bv = torch.sigmoid(bv)
        return Dist(a.data * bv)

    def add(self, a, b, **_):
        self._op("add", a, b)
        return Dist(a.data + self._v(b))

    def rsub(self, x, value, **_):
        self._op("rsub", x)
        return Dist(value - x.data)

    def sigmoid(self, x, **_):
        self._op("sigmoid", x)
        return Dist(torch.sigmoid(x.data))

    def relu(self, x, **_):
        self._op("relu", x)
        return Dist(torch.relu(x.data))

    def gt(self, a, b, **_):
        self._op("gt", a, b)
        return Dist((a.data > self._v(b)).float())

    def eq(self, x, value, dtype=None, **_):
        self._op("eq", x)
        return Dist((x.data == value).float())

    def where(self, cond, a, b, **_):
        self._op("where", cond, b)
        return Dist(torch.where(cond.data != 0, torch.as_tensor(self._v(a), dtype=torch.float32), self._v(b)))

    def bitwise_and(self, a, b, **_):
        self._op("bitwise_and", a, b)
        return Dist(a.data & self._v(b))

    def bitwise_or(self, a, b, **_):
        self._op("bitwise_or", a, b)
        return Dist(a.data | self._v(b))

    def bitwise_right_shift(self, x, n, **_):
        self._op("bitwise_right_shift", x)
        return Dist(x.data >> n)

    def bitwise_left_shift(self, x, n, **_):
        self._op("bitwise_left_shift", x)
        return Dist((x.data << n) & U32)  # uint32 on the device

    def zeros(self, shape, **_):
        self._op("zeros")
        return Dist(torch.zeros(COLS, *shape))

    def zeros_like(self, x, **_):
        self._op("zeros_like", x)
        return Dist(torch.zeros_like(x.data))

    # ---- row-wise
    def rms_norm(self, x, epsilon, weight=None, **_):
        self._op("rms_norm", x)

        def one(row):
            return row * torch.rsqrt((row * row).mean() + epsilon)

        out = _rowwise(one, x.data)
        return Dist(out if weight is None else out * weight.data)

    def matmul(self, a, b, transpose_b=False, program_config=None, **_):
        """Row by row; a program config's fused relu (the fast QSA block scores) applies to the products."""
        self._op("matmul", a, b)
        bt = b.data if not transpose_b else b.data.transpose(-1, -2)
        out = torch.stack([_rowwise(lambda row, c=c: row @ bt[c], a.data[c]) for c in range(COLS)])
        activation = getattr(program_config, "fused_activation", None)
        if activation is not None:
            assert activation.op_type == device_ttnn.UnaryOpType.RELU, activation
            out = torch.relu(out)
        return Dist(out)

    def sum(self, x, dim, keepdim=False, **_):
        self._op("sum", x)
        return Dist(x.data.sum(dim=_d(dim), keepdim=keepdim))

    # ---- data movement
    def to_layout(self, x, layout, **_):
        self._op("to_layout", x)
        return Dist(x.data.clone(), layout)

    def _padded(self, x, dim):
        """Whether dim of the TILE tensor x is one of its tile dims and not whole tiles (ttnn then goes row-major)."""
        rank = len(x.shape)
        dim = dim if dim >= 0 else rank + dim
        return x.layout == "tile" and dim >= rank - 2 and x.shape[dim] % self.TILE_SIZE != 0

    def _fallback(self, name, count):
        """The data-movement ops ttnn adds around an op it runs row-major (untilize, tilize), counted as device ops."""
        for _ in range(count):
            self._op(name)

    def to_memory_config(self, x, memory_config, **_):
        """A move to another memory: a new tensor (the stand-in does not track where a tensor is)."""
        self._op("to_memory_config", x)
        return Dist(x.data.clone())

    @staticmethod
    def reshape(x, shape, **_):
        return Dist(x.data.reshape(COLS, *shape), getattr(x, "layout", "tile"))

    def slice(self, x, start, end, output_tensor=None, **_):
        whole = tuple(start) == (0,) * len(start) and tuple(end) == x.shape
        if whole and output_tensor is None:  # the device returns the tensor itself
            return x
        self._op("slice", x)
        rank = len(x.shape)
        if x.layout == "tile" and any(start[d] % self.TILE_SIZE for d in (rank - 2, rank - 1)):
            self._fallback("slice_rm_path", 2)  # ttnn.slice: untilize the input, slice, tilize the result
        part = x.data[(slice(None),) + tuple(slice(s, e) for s, e in zip(start, end))].clone()
        if output_tensor is None:
            return Dist(part, x.layout)
        assert part.shape == output_tensor.data.shape, f"slice {tuple(part.shape)} into {output_tensor.shape}"
        output_tensor.data.copy_(part)  # straight into the caller's buffer, which it returns
        return output_tensor

    def concat(self, parts, dim, **_):
        self._op("concat", *parts)
        if any(self._padded(p, dim) for p in parts):  # ttnn.concat: untilize every part, concat, tilize
            self._fallback("concat_rm_path", len(parts) + 1)
        return Dist(torch.cat([p.data for p in parts], dim=_d(dim)), parts[0].layout)

    def pad(self, x, padding, value, **_):
        """Padding after each dim ((before, after) per dim, before 0: the device pads tiles only at the end)."""
        self._op("pad", x)
        assert all(before == 0 for before, _ in padding), padding
        out = x.data
        for d, (_, after) in enumerate(padding):
            if after:
                fill = torch.full((*out.shape[: d + 1], after, *out.shape[d + 2 :]), float(value), dtype=out.dtype)
                out = torch.cat([out, fill], dim=d + 1)
        return Dist(out.clone(), x.layout)

    def transpose(self, x, a, b, **_):
        self._op("transpose", x)
        return Dist(x.data.transpose(_d(a), _d(b)).contiguous())

    def repeat(self, x, shape, **_):
        self._op("repeat", x)
        return Dist(x.data.repeat(1, *shape))

    def copy(self, src, dst):
        self._op("copy", src)
        assert src.shape == dst.shape, f"copy {src.shape} into {dst.shape}"
        dst.data.copy_(src.data)

    def deallocate(self, x):
        x.freed = True

    def mesh_partition(self, x, dim, cluster_axis):
        """Chip c keeps the c-th of COLS equal parts of dim (x replicated over the row)."""
        self._op("mesh_partition", x)
        assert torch.equal(x.data, x.data[:1].expand_as(x.data)), "mesh_partition of a tensor not replicated"
        parts = x.data[0].chunk(COLS, dim=dim)
        return Dist(torch.stack([p.clone() for p in parts]), x.layout)

    def all_gather(self, x, dim, cluster_axis, **_):
        self._op("all_gather", x)
        if self._padded(x, dim):  # ttnn's composite all_gather: all_broadcast, then a concat of the COLS parts
            self._fallback("all_gather_composite", COLS + 2)
        whole = torch.cat(list(x.data), dim=dim)
        return Dist(whole[None].expand(COLS, *whole.shape).clone(), x.layout)

    # ---- caches and selection
    def paged_update_cache(self, cache, row, update_idxs_tensor, share_cache=None):
        """Chip c writes row [1, B, 1, D] (B users) to its cache [1, 1, rows, D]: user b's row to cache row
        update_idxs[b] (-1: skips), in user order. B > 1 needs share_cache (the cache has one batch)."""
        self._op("paged_update_cache", row, update_idxs_tensor)
        users = row.shape[1]
        assert row.shape == (1, users, 1, cache.shape[-1]), f"cache row input {row.shape}"
        assert update_idxs_tensor.data[0].numel() == users, f"{users} users, update_idxs {update_idxs_tensor.shape}"
        assert users == 1 or share_cache, f"{users} users into a one-batch cache without share_cache"
        self.cache_writes.append((users, bool(share_cache)))
        for c in range(COLS):
            for b in range(users):
                index = int(update_idxs_tensor.data[c].flatten()[b])
                if index != -1:
                    cache.data[c, 0, 0, index] = row.data[c, 0, b, 0]

    def topk_large_indices(self, x, k, expand_ratio=None):
        """The k largest of each row (ties: the lower index first); SENTINEL where fewer than k are finite. With
        expand_ratio r (the op's fused expansion, main's TEN-79): each block's r tokens, part o holding block * r + o
        for every block (SENTINEL stays SENTINEL), the parts side by side, as the ops it replaced made them."""
        self._op("topk_large_indices", x)
        values = x.data
        order = torch.sort(values, dim=-1, descending=True, stable=True).indices[..., :k]
        finite = torch.gather(values, -1, order) > float("-inf")
        blocks = torch.where(finite, order, torch.tensor(SENTINEL))
        if expand_ratio is None:
            return Dist(blocks)
        sentinel = blocks == SENTINEL
        parts = [torch.where(sentinel, blocks, blocks * expand_ratio + o) for o in range(expand_ratio)]
        return Dist(torch.cat(parts, dim=-1), "rm")


def rope_rows(x, cos, sin, rd):
    """HF rotate-half on the leading rd dims of x (cos / sin broadcast against x[..., :rd]); the rest passes."""
    xr, rest = x[..., :rd], x[..., rd:]
    half = rd // 2
    rot = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    return torch.cat([xr * cos + rot * sin, rest], dim=-1)


def apply_partial_rope_decode(x, cos, sin, n_heads, batch_size, rope_dim):
    """x [1, B, heads, HD], cos / sin [1, B, 1, rope_dim]."""
    assert cos.shape == (1, batch_size, 1, rope_dim), cos.shape
    return Dist(rope_rows(x.data, cos.data, sin.data, rope_dim))


def apply_partial_rope_prefill(x, cos, sin, n_heads, rope_dim):
    """x [1, heads, S, HD], cos / sin [1, 1, S, rope_dim]."""
    assert cos.shape == (1, 1, x.shape[2], rope_dim), (cos.shape, x.shape)
    return Dist(rope_rows(x.data, cos.data, sin.data, rope_dim))


def rope_host(positions):
    """The stand-in RoPE table: positions int [...] -> cos, sin fp32 [..., ROPE_DIM]."""
    freq = 1.0 / (10.0 ** (torch.arange(ROPE_DIM // 2) / (ROPE_DIM // 2)))
    angle = torch.as_tensor(positions, dtype=torch.float32)[..., None] * freq
    angle = torch.cat([angle, angle], dim=-1)
    return angle.cos(), angle.sin()


class TorchKVCache:
    """SparseKVCache's semantics: write_at writes N rows from a per-chip row (SKIP: none); attend: each query row over
    the cache rows its index row lists (SENTINEL ends it), softmax(q . k * scale) @ v."""

    def __init__(self):
        self.k = torch.zeros(COLS, MAX_SEQ, HD)
        self.v = torch.zeros(COLS, MAX_SEQ, HD)

    def write_at(self, k, v, positions):
        n = k.shape[-2]
        assert k.shape == v.shape == (1, 1, n, HD), (k.shape, v.shape)
        for c in range(COLS):
            p = int(positions.data[c].flatten()[0]) & U32
            if p == SKIP:
                continue
            assert p + n <= MAX_SEQ, f"chip {c}: rows {p}..{p + n} outside the cache"
            self.k[c, p : p + n] = k.data[c, 0, 0]
            self.v[c, p : p + n] = v.data[c, 0, 0]

    def attend(self, q, indices, scale):
        G, S = q.shape[1], q.shape[2]
        out = torch.zeros(COLS, 1, G, S, HD)
        for c in range(COLS):
            for s in range(S):
                rows = [int(i) for i in indices.data[c, 0, 0, s].tolist() if int(i) & U32 != SENTINEL]
                assert rows, f"chip {c}: query row {s} lists no cache row"
                keys, values = self.k[c, rows], self.v[c, rows]
                for g in range(G):
                    w = torch.softmax(_rowwise(lambda row: keys @ row, q.data[c, 0, g, s][None])[0] * scale, dim=-1)
                    out[c, 0, g, s] = w @ values
        return Dist(out)


def _ints(*shape, seed, scale=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-scale, scale + 1, shape, generator=g).float()


def _replicated(x):
    return Dist(x[None].expand(COLS, *x.shape).clone())


def make_attention(seed=0, kv_write_transposed=True):
    """A Qwen38SlotAttention (and its SlotQSAIndexer) on the stand-ins, its caches zero."""
    w = {
        name: _ints(*shape, seed=seed + i, scale=2) / 4
        for i, (name, shape) in enumerate(
            [
                ("qg", (DIM, 2 * NH * HD)),
                ("k", (DIM, NKV * HD)),
                ("v", (DIM, NKV * HD)),
                ("i", (DIM, (NHI + 1) * HDI)),
                ("o", (NH * HD, DIM)),
            ]
        )
    }

    def linear(x, weight):
        return Dist(torch.stack([_rowwise(lambda row: row @ weight, x.data[c]) for c in range(COLS)]))

    idx = object.__new__(SlotQSAIndexer)
    idx.mesh = SimpleNamespace(shape=(1, COLS))
    idx.cfg = IndexerConfig(
        hidden=DIM,
        n_heads=NHI,
        head_dim=HDI,
        budget=BUDGET,
        compress_ratio=RATIO,
        rope=SimpleNamespace(dim=ROPE_DIM),
        eps=1e-6,
    )
    blocks = MAX_SEQ // RATIO
    idx._acc = Dist(torch.zeros(COLS, 1, 1, 1, HDI))
    idx._block_cache = Dist(torch.zeros(COLS, 1, 1, blocks, HDI))
    idx._last_tokens = _replicated(((torch.arange(blocks) + 1) * RATIO - 1).float().reshape(1, 1, 1, blocks))
    idx.q_norm = _replicated(1.0 + _ints(1, 1, 1, HDI, seed=seed + 7) / 8)
    idx.k_norm = _replicated(1.0 + _ints(1, 1, 1, HDI, seed=seed + 8) / 8)
    idx._rope_offset = 0
    idx._row_shard = lambda cores=1: f"row_shard x{cores}"
    idx.grid = device_ttnn.CoreCoord(12, 10)  # the Galaxy's compute grid (the fast block scores' program configs)
    idx._head_rows = {n: _replicated(head_sum_rows(n, NHI)[None, None]) for n in range(1, TorchTT.TILE_SIZE // NHI + 1)}

    def project(x):
        qk = linear(x, w["i"]).data  # [COLS, 1, 1, T, (NHI + 1) * HDI]
        T = qk.shape[-2]
        heads = qk.reshape(COLS, 1, T, NHI + 1, HDI).permute(0, 1, 3, 2, 4)  # [COLS, 1, NHI + 1, T, HDI]
        return Dist(heads[:, :, :NHI].contiguous()), Dist(heads[:, :, NHI:].contiguous())

    idx._project = project

    att = object.__new__(Qwen38SlotAttention)
    att.mesh = SimpleNamespace(shape=(1, COLS))
    att.model_args = SimpleNamespace(tp_axis=1, max_seq_len=MAX_SEQ)
    att.NH, att.NKV, att.HD, att.group = NH, NKV, HD, NH // NKV
    att.scale, att.rope_dim = HD**-0.5, ROPE_DIM
    att.opts = SLOT_ATTENTION_OPTS
    att.kv_write_transposed = kv_write_transposed
    att.q_gamma = _replicated(1.0 + _ints(1, 1, 1, HD, seed=seed + 9) / 8)
    att.k_gamma = _replicated(1.0 + _ints(1, 1, 1, HD, seed=seed + 10) / 8)
    att.tw = {"wo": w["o"]}
    att.kv_caches = [TorchKVCache() for _ in range(NKV)]
    att.indexer = idx
    att.reset_state = lambda: None
    att._qkv = lambda x: (linear(x, w["qg"]), linear(x, w["k"]), linear(x, w["v"]))
    att._wo_proj = linear

    def make_heads(qg, kp, vp, B):
        q_gate = qg.data.reshape(COLS, 1, B, NH, 2 * HD)
        return (
            Dist(q_gate[..., :HD].contiguous()),
            Dist(q_gate[..., HD:].contiguous()),
            Dist(kp.data.reshape(COLS, 1, B, NKV, HD).clone()),
            Dist(vp.data.reshape(COLS, 1, B, NKV, HD).clone()),
        )

    att._make_heads_decode = make_heads
    att._concat_heads_decode = lambda gated, B: Dist(gated.data.reshape(COLS, 1, B, NH * HD).clone())
    return att


def patch_modules(monkeypatch, tt):
    """The stand-in in place of ttnn and the RoPE helpers in the modules the attention block runs."""
    from models.demos.qwen38_flash_next.tt import attention, ple_slots, qsa_indexer
    from models.demos.qwen38_flash_next.tt import slot_attention as sa

    for module in (sa, qsa_indexer, attention, ple_slots):
        monkeypatch.setattr(module, "ttnn", tt, raising=False)
    monkeypatch.setattr(sa, "apply_partial_rope_decode", apply_partial_rope_decode)
    monkeypatch.setattr(sa, "apply_partial_rope_prefill", apply_partial_rope_prefill)
    monkeypatch.setattr(qsa_indexer, "apply_partial_rope_prefill", apply_partial_rope_prefill)


def chip_scalar(values, dtype=torch.float32):
    """[COLS] -> Dist [1, 1, 1, 1] per chip."""
    return Dist(torch.as_tensor(values).to(dtype).reshape(COLS, 1, 1, 1, 1).clone())


def decode_step(indexer, positions, active, width):
    """One decode step's inputs as Qwen38FlashNextModel._unpack_decode makes them, on the stand-in: positions / active
    [COLS] -> SimpleNamespace(cos, sin, rows, positions, active, qsa) (the SlotPass fields the attention reads)."""
    positions = torch.as_tensor(positions, dtype=torch.long)
    active = torch.as_tensor(active, dtype=torch.bool)
    f = {name: v[0] for name, v in indexer.decode_fields(positions[None], active[None]).items()}  # [COLS, width]

    def rope(at):
        cos, sin = rope_host(at)  # [COLS, ROPE_DIM]
        return Dist(cos.reshape(COLS, 1, 1, 1, ROPE_DIM)), Dist(sin.reshape(COLS, 1, 1, 1, ROPE_DIM))

    def row(name):
        return Dist(f[name].reshape(COLS, 1, 1, 1, -1).clone())

    qsa = QSADecodeInputs(width)
    for name in ("keep", "hold", "query"):
        qsa.tensors[name] = Dist(f[name].float().reshape(COLS, 1, 1, 1, 1))
    qsa.tensors["store_index"] = Dist(f["store_index"].to(torch.int64).reshape(COLS, 1, 1, 1, 1))
    for name in ("dense", "mask", "inv", "tail"):
        qsa.tensors[name] = Dist((f[name].to(torch.int64) & U32).reshape(COLS, 1, 1, 1, -1).clone())
    qsa.tensors["q_cos"], qsa.tensors["q_sin"] = rope(f["q_pos"][:, 0])
    qsa.tensors["store_cos"], qsa.tensors["store_sin"] = rope(f["store_pos"][:, 0])
    cos, sin = rope(torch.where(active, positions, 0))
    rows = chip_scalar(torch.where(active, positions, torch.tensor(SKIP)), torch.int64)
    return SimpleNamespace(cos=cos, sin=sin, rows=rows, positions=positions[None], active=active[None], qsa=qsa)
