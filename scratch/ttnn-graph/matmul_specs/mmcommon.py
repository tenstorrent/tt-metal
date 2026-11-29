"""Shared helpers of the matmul-shape collectors.

``setup`` must run before ``import ttnn``. It pins the architecture, the worker grid the stand-in
reports (11x10 on Blackhole: what a QuietBox 2 p300 reports and what get_matmul_core_grid clamps a
Galaxy to; 8x9 on a Wormhole Galaxy, 8x8 on other Wormhole meshes), the system device count and
the tt-metal source tree whose models are recorded (``--tree``, by default the tt-metal checkout
next to ttnn-graph).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

STANDIN = str(Path(__file__).resolve().parents[1] / "src")
DEFAULT_TREE = Path(__file__).resolve().parents[2] / "tt-metal"

MATMUL_OPS = {
    "experimental.minimal_matmul",
    "experimental.minimal_matmul_split",
    "experimental.all_gather_minimal_matmul_async",
    "experimental.strided_all_gather_minimal_matmul_async",
    "experimental.minimal_matmul_strided_reduce_scatter_async",
    "experimental.dit_minimal_matmul_addcmul_fused",
    "experimental.all_gather_matmul_async",
    "matmul",
    "linear",
}

_CALLERS: dict[int, list[str]] = {}


def setup(*, arch: str, mesh_devices: int, tree: str | Path | None = None) -> None:
    os.environ["ARCH_NAME"] = arch
    tree = Path(tree or DEFAULT_TREE).resolve()
    # MM_GRID overrides the default: 11x10 on Blackhole, 8x9 on a Wormhole Galaxy (32 chips), and
    # otherwise the stand-in's 8x8.
    default = "11x10" if arch == "blackhole" else "8x9" if mesh_devices == 32 else ""
    grid = os.environ.get("MM_GRID") or default
    if grid:
        os.environ["TTNN_GRAPH_COMPUTE_GRID"] = grid
    else:
        os.environ.pop("TTNN_GRAPH_COMPUTE_GRID", None)
    os.environ["TTNN_GRAPH_NUM_DEVICES"] = str(mesh_devices)
    sys.path.insert(0, STANDIN)
    sys.path.insert(1, str(tree))
    _install_stack_capture(str(tree))


def _install_stack_capture(tree: str) -> None:
    """Record, per op, the tt_dit frames that issued it (innermost first)."""
    import ttnn_graph.graph as g

    original = g.Graph.add_op

    def add_op(self, **kwargs):  # noqa: ANN001, ANN003, ANN202
        record = original(self, **kwargs)
        frames = []
        frame = sys._getframe(1)  # noqa: SLF001
        probe = frame
        while probe is not None and probe.f_code.co_filename.startswith(STANDIN):
            probe = probe.f_back
        if probe is not None:
            record.location = f"{g._shorten(probe.f_code.co_filename)}:{probe.f_lineno}"
        while frame is not None and len(frames) < 12:
            name = frame.f_code.co_filename
            if name.startswith(tree + os.sep) and "/models/" in name:
                rel = name[len(tree) + 1 :].removeprefix("models/tt_dit/")
                frames.append(f"{rel}:{frame.f_lineno}")
            frame = frame.f_back
        _CALLERS[record.id] = frames
        return record

    g.Graph.add_op = add_op


def param_names(module, prefix: str = "") -> dict[int, str]:  # noqa: ANN001
    """Tensor id of every materialized parameter -> its dotted name."""
    out: dict[int, str] = {}
    for name, child in module.named_children():
        out.update(param_names(child, f"{prefix}{name}."))
    for name, parameter in module.named_parameters():
        data = getattr(parameter, "data", None)
        if data is not None and hasattr(data, "id"):
            out[data.id] = f"{prefix}{name}"
    return out


def _arg_tensor(attrs: dict, *names: str) -> int | None:
    for n in names:
        v = attrs.get(n)
        if isinstance(v, dict) and "__tensor__" in v:
            return v["__tensor__"]
    return None


def _writers(graph) -> dict[int, list[int]]:  # noqa: ANN001
    """Tensor id -> ids of every op that outputs it (persistent CCL buffers are written repeatedly)."""
    out: dict[int, list[int]] = {}
    for op in graph.ops:
        for t in op.outputs:
            out.setdefault(t, []).append(op.id)
    return out


def _trace_param(graph, writers, tid: int, before: int, params: dict[int, str]) -> str | None:  # noqa: ANN001
    """Follow the writers (e.g. FSDP unsqueeze -> all_gather into a persistent buffer -> reshape)
    back to a parameter."""
    for _ in range(8):
        if tid in params:
            return params[tid]
        ids = [i for i in writers.get(tid, []) if i < before]
        if not ids:
            return None
        producer = graph.ops[ids[-1]]
        before = producer.id
        if not producer.inputs:
            return None
        tid = producer.inputs[0]
    return None


def _role_frame(frames: list[str]) -> str:
    """The innermost frame outside the generic layers (linear.py etc.), i.e. the model call site."""
    for f in frames:
        if not f.startswith(("layers/linear.py", "layers/module.py", "layers/feedforward.py", "utils/")):
            return f
    return frames[0] if frames else "?"


def extract(start: int, end: int, params: dict[int, str]) -> list[dict]:
    from ttnn_graph import GRAPH

    rows = []
    writers = _writers(GRAPH)
    for op in GRAPH.ops[start:end]:
        if op.op not in MATMUL_OPS:
            continue
        a = op.attrs
        x = _arg_tensor(a, "input_tensor", "input_tensor_a", "matmul_input_tensor")
        k_parts = None
        if x is None and isinstance(a.get("input_tensor"), list):  # [prefix, suffix] concat over K
            ids = [v["__tensor__"] for v in a["input_tensor"]]
            x = ids[0]
            k_parts = [GRAPH.tensors[i].shape[-1] for i in ids]
        w = _arg_tensor(a, "weight_tensor", "input_tensor_b", "matmul_weight_tensor")
        xs = list(GRAPH.tensors[x].shape)
        ws = list(GRAPH.tensors[w].shape)
        name = _trace_param(GRAPH, writers, w, op.id, params)
        config = {}
        for key in ("config", "program_config", "core_grid", "compute_kernel_config"):
            if a.get(key) is not None:
                config[key] = a[key]
        flags = {}
        for key in (
            "chunks",
            "chunk_sizes",
            "fuse_swiglu",
            "fused_activation",
            "activation",
            "force_transpose",
            "transpose_core_grid",
            "num_workers_per_link",
            "dim",
            "cluster_axis",
            "topology",
            "num_links",
            "dtype",
            "transpose_b",
        ):
            if key in a and a[key] is not None:
                flags[key] = a[key]
        has_bias = any(_arg_tensor(a, k) is not None for k in ("bias", "bias_tensor"))
        if a.get("addcmul_input_tensor1") is not None or a.get("fused_ternary_input_a") is not None:
            flags["addcmul"] = True
        frames = _CALLERS.get(op.id, [])
        rows.append(
            {
                "op": op.op,
                "weight": name,
                "x_shape": xs,
                "w_shape": ws,
                "x_dtype": GRAPH.tensors[x].dtype,
                "w_dtype": GRAPH.tensors[w].dtype,
                "out_dtype": GRAPH.tensors[op.outputs[0]].dtype if op.outputs else None,
                "M": math.prod(xs[:-1]),
                "M_rows": xs[-2] if len(xs) >= 2 else 1,
                "K": ws[-2],
                "K_in": sum(k_parts) if k_parts else xs[-1],
                "K_parts": k_parts,
                "N": ws[-1],
                "bias": has_bias,
                "config": config,
                "flags": flags,
                "location": op.location,
                "site": _role_frame(frames),
                "frames": frames[:6],
            }
        )
    return rows


def dump(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1, default=str))


def transformer_config(repo: str) -> dict:
    """The transformer config of a Hugging Face repo, from the local hub cache (HF_HUB_CACHE)."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo, "transformer/config.json")
    if not isinstance(path, str):
        msg = f"{repo}: transformer/config.json is not in the Hugging Face cache; download it first"
        raise FileNotFoundError(msg)
    return json.loads(Path(path).read_text())
