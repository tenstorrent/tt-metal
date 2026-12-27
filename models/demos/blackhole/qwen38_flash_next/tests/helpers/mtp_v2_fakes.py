# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A torch-backed ``ttnn`` for the MTP v2 no-device tests: fake tensors with a mesh topology, the fake ops over them,
the chunk kernel fakes and the source-pinning helpers."""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.experimental.gated_attention_gated_deltanet.torch_functional.delta_rule_ops import chunk_gated_delta_rule

ROOT = Path(__file__).resolve().parents[2]  # the model package
GDN_SOURCE = ROOT / "ttnn" / "gdn.py"
PLE_SOURCE = ROOT / "ttnn" / "ple.py"
LAYER_SOURCE = ROOT / "ttnn" / "layer.py"
TP = 4
ROWS = 5
HEADS = 12
HEAD_DIM = 128


# --------------------------------------------------------------------------- torch-backed ttnn


class _DType:
    def __init__(self, name: str, torch_dtype: torch.dtype) -> None:
        self.name, self.torch = name, torch_dtype

    def __repr__(self) -> str:
        return self.name


BF16 = _DType("bfloat16", torch.bfloat16)
FP32 = _DType("float32", torch.float32)
TILE, ROW_MAJOR = "TILE_LAYOUT", "ROW_MAJOR_LAYOUT"
_ids = itertools.count(1)


class PlacementReplicate:
    pass


class PlacementShard:
    def __init__(self, dim: int) -> None:
        self.dim = dim


class TensorTopology:
    def __init__(self, distribution_shape, placements, mesh_coords) -> None:
        self._shape, self._placements, self._coords = tuple(distribution_shape), list(placements), list(mesh_coords)

    def distribution_shape(self):
        return self._shape

    def placements(self):
        return self._placements

    def mesh_coords(self):
        return self._coords


def _topology(shard_dim: int | None) -> TensorTopology:
    second = PlacementReplicate() if shard_dim is None else PlacementShard(shard_dim)
    return TensorTopology((1, TP), [PlacementReplicate(), second], [(0, column) for column in range(TP)])


class FakeTensor:
    """One tensor per mesh device; ``locals`` are the four torch shards."""

    def __init__(self, locals_, dtype: _DType, layout: str = TILE, shard_dim: int | None = None) -> None:
        self.locals = list(locals_)
        assert len(self.locals) == TP and all(t.dtype == dtype.torch for t in self.locals), dtype
        self.dtype, self.layout = dtype, layout
        self.topology = _topology(shard_dim)
        self.tensor_id = next(_ids)
        self.alive = True

    @property
    def shape(self):
        return tuple(self.locals[0].shape)

    def device(self):
        return "mesh"

    def memory_config(self):
        return "DRAM_MEMORY_CONFIG"

    def tensor_topology(self):
        return self.topology

    def update_tensor_topology(self, topology) -> None:
        self.topology = topology

    def torch_shards(self) -> list[torch.Tensor]:
        assert self.alive, "read of a deallocated tensor"
        return self.locals


def _rowwise(fn, x: torch.Tensor) -> torch.Tensor:
    rows = x.reshape(-1, x.shape[-1])
    return torch.stack([fn(row) for row in rows]).reshape(x.shape)


def _unary(fn, dtype_keep=True):
    def op(tensor, *args, memory_config=None, output_tensor=None, **kwargs):
        results = [_rowwise(fn, t) for t in tensor.torch_shards()]
        if output_tensor is not None:
            assert output_tensor.dtype is tensor.dtype and output_tensor.shape == tuple(results[0].shape)
            for target, result in zip(output_tensor.locals, results):
                target.copy_(result)
            return output_tensor
        return FakeTensor(results, tensor.dtype, tensor.layout)

    return op


def _softplus(tensor, *, beta, threshold, memory_config=None):
    """``ttnn.softplus`` as fp32 torch softplus; the device op's SFPU error (4.7e-4 relative, never a flush to 0 on
    4x p150) is below the 1e-3 envelope the gate probe asserts, so the fake stands in for it honestly."""

    assert tensor.dtype is FP32 and (beta, threshold) == (1.0, 20.0), (tensor.dtype, beta, threshold)
    return FakeTensor(
        [_rowwise(lambda row: F.softplus(row, beta, threshold), t) for t in tensor.torch_shards()], FP32, tensor.layout
    )


def _binary(torch_op):
    def op(
        a,
        b,
        *,
        memory_config=None,
        output_tensor=None,
        dtype=None,
        input_tensor_b_activations=None,
        activations=None,
        fast_and_approximate_mode=None,
    ):
        # Mixed float dtypes compute in fp32; the output keeps input_a's dtype unless ``dtype`` says otherwise.
        out_dtype = dtype or a.dtype
        compute = (
            FP32 if dtype is FP32 or a.dtype is FP32 or (isinstance(b, FakeTensor) and b.dtype is FP32) else a.dtype
        )
        results = []
        for index, x in enumerate(a.torch_shards()):
            y = b.torch_shards()[index] if isinstance(b, FakeTensor) else b
            if isinstance(y, torch.Tensor):
                if input_tensor_b_activations:
                    assert input_tensor_b_activations == ["EXP"]
                    y = torch.exp(y)
                x, y = x.to(compute.torch), y.to(compute.torch)
            result = torch_op(x, y).to(out_dtype.torch)
            # No fused output activation is modeled: the device's fused SOFTPLUS flushed to 0 below about -5.
            assert not activations, activations
            results.append(result)
        if output_tensor is not None:
            assert output_tensor.dtype is out_dtype and output_tensor.shape == tuple(results[0].shape), (
                output_tensor.shape,
                tuple(results[0].shape),
            )
            for target, result in zip(output_tensor.locals, results):
                target.copy_(result)
            return output_tensor
        return FakeTensor(results, out_dtype, a.layout)

    return op


def _compare(torch_op):
    def op(a, b, *, memory_config=None, dtype=None):
        out_dtype = dtype or a.dtype
        results = []
        for index, x in enumerate(a.torch_shards()):
            y = b.torch_shards()[index] if isinstance(b, FakeTensor) else b
            results.append(torch_op(x, y).to(out_dtype.torch))
        return FakeTensor(results, out_dtype, a.layout)

    return op


def _mapped(fn):
    def op(tensor, *args, memory_config=None, **kwargs):
        return FakeTensor([fn(t, *args, **kwargs) for t in tensor.torch_shards()], tensor.dtype, tensor.layout)

    return op


def _slice(tensor, start, end, *, memory_config=None, output_tensor=None):
    index = tuple(slice(s, e) for s, e in zip(start, end))
    pieces = [t[index].clone() for t in tensor.torch_shards()]
    if output_tensor is not None:
        for target, piece in zip(output_tensor.locals, pieces):
            assert target.shape == piece.shape, (target.shape, piece.shape)
            target.copy_(piece)
        return output_tensor
    return FakeTensor(pieces, tensor.dtype, tensor.layout)


def _pad(tensor, padding, value=0.0, *, memory_config=None):
    flat = [amount for pair in reversed(padding) for amount in pair]
    return FakeTensor([F.pad(t, flat, value=value) for t in tensor.torch_shards()], tensor.dtype, tensor.layout)


def _concat(tensors, dim, *, memory_config=None):
    return FakeTensor(
        [torch.cat([t.torch_shards()[index] for t in tensors], dim=dim) for index in range(TP)],
        tensors[0].dtype,
        tensors[0].layout,
    )


def _linear_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    rows = x.reshape(-1, x.shape[-1])
    out = torch.stack([(row[None].float() @ w.float())[0] for row in rows])
    return out.reshape(*x.shape[:-1], w.shape[-1]).to(x.dtype)


def _linear(a, w, *, memory_config=None, program_config=None, compute_kernel_config=None):
    return FakeTensor(
        [_linear_rows(x, wt.reshape(wt.shape[-2], wt.shape[-1])) for x, wt in zip(a.torch_shards(), w.torch_shards())],
        a.dtype,
        a.layout,
    )


def _matmul(
    a,
    b,
    *,
    memory_config=None,
    dtype=None,
    program_config=None,
    compute_kernel_config=None,
    optional_output_tensor=None,
):
    """fp32 accumulation over the products, one rounding into the output dtype (the fp32_dest_acc_en form)."""

    out_dtype = dtype or a.dtype
    results = [
        torch.matmul(x.float(), y.float()).to(out_dtype.torch) for x, y in zip(a.torch_shards(), b.torch_shards())
    ]
    if optional_output_tensor is not None:
        assert optional_output_tensor.dtype is out_dtype and optional_output_tensor.shape == tuple(results[0].shape)
        for target, result in zip(optional_output_tensor.locals, results):
            target.copy_(result)
        return optional_output_tensor
    return FakeTensor(results, out_dtype, a.layout)


def _tile_pages(x: torch.Tensor) -> torch.Tensor:
    """The TILE-layout page order of a logical tensor: batch dims, then the 32x32 tiles row by row (zero padded)."""

    *batch, rows, cols = x.shape
    padded_rows, padded_cols = -(-rows // 32) * 32, -(-cols // 32) * 32
    padded = F.pad(x.reshape(-1, rows, cols), (0, padded_cols - cols, 0, padded_rows - rows))
    tiles = padded.reshape(-1, padded_rows // 32, 32, padded_cols // 32, 32).permute(0, 1, 3, 2, 4)
    return tiles.reshape(-1, 32, 32)


def _from_tile_pages(pages: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    *batch, rows, cols = shape
    padded_rows, padded_cols = -(-rows // 32) * 32, -(-cols // 32) * 32
    count = 1
    for size in batch:
        count *= size
    assert pages.shape[0] == count * (padded_rows // 32) * (padded_cols // 32), (pages.shape, shape)
    tiles = pages.reshape(count, padded_rows // 32, padded_cols // 32, 32, 32).permute(0, 1, 3, 2, 4)
    return tiles.reshape(count, padded_rows, padded_cols)[:, :rows, :cols].reshape(shape).clone()


def _view(tensor, shape, *, memory_config=None):
    """``ttnn.experimental.view``: the same device pages read back under a new shape (a metadata change), i.e.
    the tile pages of the input reinterpreted in the output's tile grid.  Modelled faithfully so a view whose
    logical (row-major) meaning differs from a torch reshape is caught."""

    return FakeTensor(
        [_from_tile_pages(_tile_pages(x), tuple(shape)) for x in tensor.torch_shards()], tensor.dtype, tensor.layout
    )


def _rms_norm(tensor, *, epsilon, weight=None, memory_config=None, compute_kernel_config=None):
    def per_device(x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        def norm_row(row: torch.Tensor) -> torch.Tensor:
            row32 = row.float()
            y = row32 * torch.rsqrt(row32.square().mean() + epsilon)
            return y if w is None else y * w.reshape(-1).float()

        return _rowwise(norm_row, x).to(x.dtype)

    weights = weight.torch_shards() if weight is not None else [None] * TP
    return FakeTensor([per_device(x, w) for x, w in zip(tensor.torch_shards(), weights)], tensor.dtype, tensor.layout)


def _all_gather(tensor, *, dim, cluster_axis, memory_config=None):
    full = torch.cat(tensor.torch_shards(), dim=dim)
    return FakeTensor([full.clone() for _ in range(TP)], tensor.dtype, tensor.layout)


def _reduce_scatter(tensor, *, dim, cluster_axis, memory_config=None, topology=None):
    total = sum(t.float() for t in tensor.torch_shards()).to(tensor.dtype.torch)
    return FakeTensor([piece.clone() for piece in torch.chunk(total, TP, dim=dim)], tensor.dtype, tensor.layout, dim)


def _pre_all_gather(tensor, *, dtype, memory_config=None, compute_kernel_config=None):
    def stats(x: torch.Tensor) -> torch.Tensor:
        sums = x.float().square().sum(dim=-1, keepdim=True)  # one stat per (token, branch) row
        return F.pad(sums, (0, 31))

    return FakeTensor([stats(x) for x in tensor.torch_shards()], FP32, tensor.layout)


def _post_all_gather(tensor, gathered, *, epsilon, weight, memory_config=None, compute_kernel_config=None, dtype):
    outputs = []
    for x, stats, w in zip(tensor.torch_shards(), gathered.torch_shards(), weight.torch_shards()):
        total = stats[..., ::32].sum(dim=-1, keepdim=True)  # the four devices' column-0 stats
        mean = total / (TP * x.shape[-1])
        outputs.append((x.float() * torch.rsqrt(mean + epsilon) * w.float()).to(dtype.torch))
    return FakeTensor(outputs, dtype, tensor.layout)


def _sum_last(tensor, dim, keepdim, *, memory_config=None, compute_kernel_config=None):
    assert dim in (3, -1) and keepdim
    return FakeTensor(
        [
            torch.stack([row.sum() for row in x.reshape(-1, x.shape[-1])]).reshape(*x.shape[:-1], 1)
            for x in tensor.torch_shards()
        ],
        tensor.dtype,
        tensor.layout,
    )


def _from_torch(host, *, dtype, layout, device, memory_config, mesh_mapper):
    host = host.to(dtype.torch)
    if mesh_mapper == "replicate":
        return FakeTensor([host.clone() for _ in range(TP)], dtype, layout)
    kind, dims = mesh_mapper
    assert kind == "shard"
    return FakeTensor([piece.clone() for piece in torch.chunk(host, TP, dim=dims[1])], dtype, layout, dims[1])


def _moreh_full(shape, value, device, *, dtype, layout, memory_config):
    return FakeTensor([torch.full(tuple(shape), value, dtype=dtype.torch) for _ in range(TP)], dtype, layout)


def _get_device_tensors(tensor):
    return [FakeTensor([t] * TP, tensor.dtype, tensor.layout) for t in tensor.torch_shards()]


def _copy(source, target):
    for s, t in zip(source.torch_shards(), target.locals):
        t.copy_(s)
    return target


def _deallocate(tensor):
    assert tensor.alive, "double deallocation"
    tensor.alive = False


class FakeChunk:
    """``ttnn.transformer.chunk_gated_delta_rule`` with a pluggable per-device kernel model."""

    def __init__(self) -> None:
        self.impl = torch_chunk_kernel
        self.calls: list[dict] = []

    def chunk_gated_delta_rule(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        scale,
        initial_state,
        output_final_state,
        chunk_size,
        eye,
        tril,
        ones,
        masks,
        output_head_major=False,
    ):
        # v may arrive rank-3 token-major flat [B, T, HV * V] (the composite's flat-v form: the prep reader
        # addresses head h's tiles at columns 128h..; no head split), or head-split [B, T, HV, V].
        flat_v = len(v.shape) == 3
        heads_v = HEADS if flat_v else v.shape[2]
        self.calls.append(
            {
                "chunk_size": chunk_size,
                "rows": q.shape[1],
                "heads": (q.shape[2], k.shape[2], heads_v),
                "flat_v": flat_v,
                "output_head_major": output_head_major,
                "constants": (eye, tril, ones, masks),
            }
        )
        # T is one full chunk (32) or the long prefill chunk's four chunks (128): pad == 0 either way.
        rows = q.shape[1]
        assert output_final_state and chunk_size == 32 and rows in (32, 128), (chunk_size, q.shape)
        assert q.dtype is BF16 and k.dtype is BF16 and v.dtype is BF16 and g.dtype is FP32 and beta.dtype is FP32
        assert initial_state.dtype is FP32
        if flat_v:
            assert v.shape == (1, rows, HEADS * HEAD_DIM), v.shape
        outputs, states = [], []
        for index in range(TP):
            o, s = self.impl(
                q.torch_shards()[index],
                k.torch_shards()[index],
                v.torch_shards()[index].reshape(1, rows, HEADS, HEAD_DIM) if flat_v else v.torch_shards()[index],
                g.torch_shards()[index],
                beta.torch_shards()[index],
                scale,
                initial_state.torch_shards()[index],
            )
            outputs.append(o)
            states.append(s)
        if output_head_major:
            # [B*HV, T, V] TILE: the kernel's own head-major layout, fp32 on the pinned runtime.
            heads = [o.permute(0, 2, 1, 3).reshape(HEADS, rows, HEAD_DIM).contiguous() for o in outputs]
            return FakeTensor(heads, FP32, TILE), FakeTensor(states, FP32, TILE)
        return FakeTensor(outputs, FP32, ROW_MAJOR), FakeTensor(states, FP32, TILE)  # fp32 token-major, as on device


def torch_chunk_kernel(q, k, v, g, beta, scale, state):
    """The kernel's algorithm in torch: bf16 q scaled in bf16 (the composite's ``multiply(q, scale)``), GQA
    expand of the 4 key heads to the 12 value heads, fp32 WY chunk of 32 rows from ``state``; fp32 output
    (the kernel's output dtype on the pinned runtime, measured on 4x p150)."""

    q_scaled = (q.float() * scale).to(torch.bfloat16).float().repeat_interleave(HEADS // q.shape[2], dim=2)
    k_full = k.float().repeat_interleave(HEADS // k.shape[2], dim=2)
    output, final = chunk_gated_delta_rule(
        q_scaled,
        k_full,
        v.float(),
        g.float(),
        beta.float(),
        chunk_size=32,
        scale=1.0,
        initial_state=state,
        output_final_state=True,
    )
    return output.float(), final


def step_chunk_kernel(q, k, v, g, beta, scale, state):
    """Row 0 through the 1-row path's fp32 step arithmetic (the same torch calls the fake step ops make); rows
    past 0 are zero.  Used to show that everything around the recurrence is bitwise the 1-row path."""

    q_row = q[:, 0].repeat_interleave(HEADS // q.shape[2], dim=1).reshape(1, HEADS, 1, HEAD_DIM).float() * scale
    k_row = k[:, 0].repeat_interleave(HEADS // k.shape[2], dim=1).reshape(1, HEADS, 1, HEAD_DIM).float()
    v_row = v[:, 0].reshape(1, HEADS, 1, HEAD_DIM)
    beta_row = beta[:, 0].reshape(1, HEADS, 1, 1)
    g_row = g[:, 0].reshape(1, HEADS, 1, 1)
    decayed = state * torch.exp(g_row)
    v_read = torch.matmul(k_row, decayed)
    delta = v_row.to(torch.float32) - v_read
    outer = torch.matmul(k_row.transpose(2, 3), delta)
    new_state = decayed + outer * beta_row
    o_row = torch.matmul(
        q_row, new_state
    )  # [1, HEADS, 1, HEAD_DIM] fp32; the rows path casts to bf16 as the 1-row path does
    output = torch.zeros(1, q.shape[1], HEADS, HEAD_DIM, dtype=torch.float32)
    output[:, 0] = o_row[:, :, 0]
    return output, new_state


def make_fake_ttnn(chunk: FakeChunk) -> SimpleNamespace:
    return SimpleNamespace(
        bfloat16=BF16,
        float32=FP32,
        TILE_LAYOUT=TILE,
        ROW_MAJOR_LAYOUT=ROW_MAJOR,
        TILE_SIZE=32,
        DRAM_MEMORY_CONFIG="DRAM_MEMORY_CONFIG",
        L1_MEMORY_CONFIG="L1",
        L1_WIDTH_SHARDED_MEMORY_CONFIG="L1WS",
        Topology=SimpleNamespace(Linear="linear"),
        UnaryOpType=SimpleNamespace(EXP="EXP"),
        UnaryWithParam=lambda op, a, b: (op, a, b),
        MathFidelity=SimpleNamespace(HiFi4="HiFi4", HiFi2="HiFi2"),
        WormholeComputeKernelConfig=lambda **fields: ("compute_kernel_config", tuple(sorted(fields.items()))),
        experimental=SimpleNamespace(view=_view),
        TensorTopology=TensorTopology,
        PlacementReplicate=PlacementReplicate,
        PlacementShard=PlacementShard,
        ShardTensor2dMesh=lambda device, mesh_shape, dims: ("shard", dims),
        from_torch=_from_torch,
        moreh_full=_moreh_full,
        get_device_tensors=_get_device_tensors,
        deallocate=_deallocate,
        copy=_copy,
        all_gather=_all_gather,
        reduce_scatter=_reduce_scatter,
        linear=_linear,
        matmul=_matmul,
        to_memory_config=lambda t, cfg: FakeTensor([x.clone() for x in t.torch_shards()], t.dtype, t.layout),
        to_layout=lambda t, layout, memory_config=None: FakeTensor(
            [x.clone() for x in t.torch_shards()], t.dtype, layout
        ),
        slice=_slice,
        pad=_pad,
        concat=_concat,
        reshape=lambda t, shape, pad_value=None, memory_config=None: FakeTensor(
            [x.reshape(tuple(shape)).clone() for x in t.torch_shards()], t.dtype, t.layout
        ),
        repeat_interleave=_mapped(lambda x, n, dim: torch.repeat_interleave(x, n, dim=dim)),
        repeat=_mapped(lambda x, multipliers: x.repeat(*multipliers)),
        transpose=_mapped(lambda x, a, b: x.transpose(a, b).contiguous()),
        permute=_mapped(lambda x, dims: x.permute(*dims).contiguous()),
        typecast=lambda t, dtype, memory_config=None: FakeTensor(
            [x.to(dtype.torch) for x in t.torch_shards()], dtype, t.layout
        ),
        multiply=_binary(torch.mul),
        add=_binary(torch.add),
        subtract=_binary(torch.sub),
        mac=lambda a, b, c: _binary(torch.add)(_binary(torch.mul)(a, b), c),
        le=_compare(torch.le),
        eq=_compare(torch.eq),
        sigmoid=_unary(torch.sigmoid),
        softplus=_softplus,
        silu=_unary(F.silu),
        sqrt=_unary(torch.sqrt),
        abs=_unary(torch.abs),
        sign=_unary(torch.sign),
        clamp=lambda t, min=None, max=None, memory_config=None: FakeTensor(
            [x.clamp(min=min, max=max) for x in t.torch_shards()], t.dtype, t.layout
        ),
        sum=_sum_last,
        rms_norm=_rms_norm,
        rms_norm_pre_all_gather=_pre_all_gather,
        rms_norm_post_all_gather=_post_all_gather,
        transformer=chunk,
    )


def pin_stock_decode_paths(monkeypatch, fake_ttnn):
    """Route the default-on fused decode sites' stock fallbacks to the fake ttnn.  The row_gather site
    (``fused.resolve_admitted("row_gather")``) and ``edge_trim.hidden_gather`` fall back to the stock all_gather through
    their own ``import ttnn``, i.e. the real op on fake tensors.  Fake tensors fail ``row_gather.admits`` (the call
    is wrapped in try/except), so the stock all_gather of the fake serves, as the inline call did before they existed.
    """

    monkeypatch.setenv("QWEN38_EDGE_TRIM_OPTS", "")  # the merged PLE key|value matmul / embed reduce are device-only
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import (
        edge_trim,
        mm_stream,
        mm_stream2,
        row_gather,
        row_reduce,
    )

    monkeypatch.setattr(mm_stream2, "ttnn", fake_ttnn)  # mm_stream2.linear's stock fallback (not admitted for fakes)
    monkeypatch.setattr(mm_stream2, "admits", lambda *args, **kwargs: False)

    monkeypatch.setattr(row_gather, "ttnn", fake_ttnn)
    monkeypatch.setattr(row_reduce, "ttnn", fake_ttnn)  # row_reduce_or_reduce_scatter's stock reduce_scatter
    monkeypatch.setattr(mm_stream, "ttnn", fake_ttnn)  # mm_stream.linear: not admitted for fakes -> the stock linear
    monkeypatch.setattr(
        edge_trim,
        "hidden_gather",
        lambda x, *, memory_config: fake_ttnn.all_gather(x, dim=3, cluster_axis=1, memory_config=memory_config),
    )


def install_source_chunk_fake(monkeypatch, chunk):
    """Composition tests replace only the numerical recurrence boundary.

    The model calls main's public ``ttnn.transformer.chunk_gated_delta_rule``; ``FakeChunk`` (installed as the fake
    ttnn's ``transformer``) models it in torch. This retains the host oracle for projection, history, masks and
    ownership.
    """

    pin_stock_decode_paths(monkeypatch, make_fake_ttnn(chunk))


class FakePLEStage:
    """Stands in for ``mtp_v2._PLEHostStage``: the fake tensors have no ``host_buffer`` (which the persistent host stage
    addresses shard by shard), so this keeps the written row blocks (int64 words of bf16 rows) and builds the host tensor with the fake
    ``from_torch``."""

    def __init__(self, fake_ttnn, mesh_shape, model) -> None:
        self.fake_ttnn, self.mesh_shape, self.model, self.blocks = fake_ttnn, mesh_shape, model, {}

    def write(self, offset, words) -> None:
        rows = torch.from_numpy(words.copy()).view(torch.bfloat16).reshape(1, 1, len(words), -1)
        self.blocks = {start: block for start, block in self.blocks.items() if start < offset} | {offset: rows}

    @property
    def host(self):
        rows = torch.cat([self.blocks[key] for key in sorted(self.blocks)], dim=2)
        return self.fake_ttnn.from_torch(
            rows.contiguous(),
            dtype=self.fake_ttnn.bfloat16,
            layout=self.fake_ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=self.fake_ttnn.ShardTensor2dMesh(
                self.model.mesh_device, mesh_shape=self.mesh_shape, dims=(None, 3)
            ),
        )


def install_fake_ple_stage(monkeypatch, fake_ttnn) -> None:
    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2

    stages = {}  # one per verify state, as the module keeps them: the early rows stay staged for the late ones

    def stage(model, verify):
        return stages.setdefault(id(verify), FakePLEStage(fake_ttnn, mtp_v2.MESH_SHAPE, model))

    monkeypatch.setattr(mtp_v2, "_ple_stage", stage)


class FakeContract:
    """Shape/topology validation is the modules' own ``_require_shape``; placement checks are no-ops here."""

    mesh_shape = (1, TP)
    physical_ids = (0, 1, 2, 3)

    def validate_mesh(self, mesh_device) -> None:
        pass

    def validate_tensor(self, tensor, *, placement, shard_dim=None, require_device=True) -> None:
        assert tensor.alive

    def mark_local_partial(self, tensor, *, replicated_reference, expected_shape) -> None:
        assert tensor.shape == tuple(expected_shape), (tensor.shape, expected_shape)

    def mark_collective_shard(self, tensor, *, replicated_reference, shard_dim, expected_local_shape) -> None:
        assert tensor.shape == tuple(expected_local_shape), (tensor.shape, expected_local_shape)


# --------------------------------------------------------------------------- GDN under the fake


def _bf16(*shape: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape) * scale).to(torch.bfloat16)


def _cat(tensor: FakeTensor, dim: int) -> torch.Tensor:
    """The four device locals back to one host tensor along their shard dim (a copy)."""

    return torch.cat(tensor.torch_shards(), dim=dim)
