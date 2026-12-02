#!/usr/bin/env python
"""Task #1135 step 1: does our bf16 adapter merge lose or distort the adapter?

For every adapted weight of one adapter this runs the pipeline's own merge
(MiniMaxH3TurboPipeline._read_safetensors, unchanged, on a stand-in object whose base state reads one
tensor at a time) and sets the weight it produces beside the exact result base + scale * B @ A.

  merge1135.py measure <tree> <kind> <adapter.safetensors> <base transformer dir> <out.jsonl>
  merge1135.py hash    <tree> <kind> <adapter.safetensors> <base transformer dir> <out.jsonl>

kind: hyperflow | lightx2v. `measure` writes one json line per adapted weight (numbers + sha256 of the
merged weight); `hash` runs the loader again and writes only the sha256 (the second load).
Run with python -I, nice 19, on the cores the task allows. CPU only, no device.
"""

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

mode, tree, kind, adapter_path, base_dir, out_path = sys.argv[1:7]
THREADS = int(os.environ.get("MERGE1135_THREADS", "4"))
os.environ["OMP_NUM_THREADS"] = str(THREADS)
sys.path.insert(0, tree)

import torch  # noqa: E402

torch.set_num_threads(THREADS)

import ttnn  # noqa: E402

if "ttnn.comparison" not in sys.modules:  # python_env's ttnn build lacks it; the tree's file is pure python
    try:
        import ttnn.comparison  # noqa: F401
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location("ttnn.comparison", f"{tree}/ttnn/ttnn/comparison.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["ttnn.comparison"] = module
        spec.loader.exec_module(module)
        ttnn.comparison = module

from safetensors import safe_open  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402

base_dir = Path(base_dir)
F64 = torch.float64
LIMIT = int(os.environ.get("MERGE1135_LIMIT", "0"))  # smoke runs only
KEEP = set(filter(None, os.environ.get("MERGE1135_KEEP", "").split(",")))  # hash mode: weights saved whole
DUMP = set(filter(None, os.environ.get("MERGE1135_DUMP", "hyperflow").split(",")))  # hash mode: kinds saved whole


class StopEarly(Exception):
    pass


# ---- the authors' formula, read from the adapter file independently of our loader -------------------
def official_pairs(handle):
    """{model weight key: (A key, B key, scale)} by the official loaders' own rules.

    hyperflow: keys `transformer.<module>.lora_A.weight` / `lora_B.weight`; PEFT LoraConfig(r=rank,
      lora_alpha=header lora_alpha) so the side branch is scaled alpha / rank
      (Video-Rebirth/hyperflow src/hyperflow_h3/lora.py:179-194, 319-333).
    lightx2v: keys `<module>.lora_A.default.weight` / `lora_B.default.weight`; scale alpha / rank * strength,
      alpha from the file metadata (ModelTC/LightX2V lightx2v/models/networks/minimax_h3/lora.py:20-21,
      27-40, 69, 129).
    """
    metadata = handle.metadata() or {}
    keys = list(handle.keys())
    pairs = {}
    if kind == "hyperflow":
        alpha = float(metadata["lora_alpha"])
        a_suffix, b_suffix, strip = ".lora_A.weight", ".lora_B.weight", "transformer."
    else:
        alpha = float(metadata["alpha"])
        a_suffix, b_suffix, strip = ".lora_A.default.weight", ".lora_B.default.weight", ""
    for key in keys:
        if not key.endswith(a_suffix):
            continue
        module = key[: -len(a_suffix)]
        if not module.startswith(strip):
            raise ValueError(f"unexpected key {key}")
        rank = handle.get_slice(key).get_shape()[0]
        pairs[module[len(strip) :] + ".weight"] = (key, module + b_suffix, alpha / rank)
    return pairs


# ---- a base state that holds one tensor at a time --------------------------------------------------
class LazyState(dict):
    """Stands in for the dict MiniMaxH3Pipeline._read_safetensors returns (every shard loaded, 65 GB)."""

    def __init__(self, on_set):
        super().__init__()
        self.weight_map = json.loads((base_dir / "diffusion_pytorch_model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.on_set = on_set
        self.last = (None, None)

    def get(self, key, default=None):
        shard = self.weight_map.get(key)
        if shard is None:
            return default
        if self.last[0] != key:
            with safe_open(str(base_dir / shard), framework="pt", device="cpu") as handle:
                self.last = (key, handle.get_tensor(key))
        return self.last[1]

    def __setitem__(self, key, value):
        self.on_set(key, self.get(key), value)


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.int16).numpy().tobytes()).hexdigest()


def bf16_step(values):
    """bf16 spacing at each value: 2^(floor(log2|w|) - 7) (1.0 where the value is 0, which callers count)."""
    _, exponent = torch.frexp(values.abs().float())
    return torch.pow(2.0, (exponent - 8).double())


def top_singular(matrix, iterations=8):
    """Largest singular value by power iteration (float32 matvecs, float64 norms)."""
    generator = torch.Generator().manual_seed(1135)
    v = torch.randn(matrix.shape[1], generator=generator)
    v /= v.norm()
    sigma = 0.0
    for _ in range(iterations):
        u = matrix @ v
        sigma = float(u.double().norm())
        u /= sigma
        v = matrix.T @ u
        v /= float(v.double().norm())
    return sigma


ERR_BUFFERS = {}  # one float32 error matrix per (name, shape), reused across layers
ROWS = 384  # rows per block: every block's temporaries stay small, in float64


def measure(key, base_bf16, ours_bf16, a, b, scale, out):
    """All sums in float64, block by block: exact = base + scale * B @ A is never rounded."""
    started = time.time()
    rows, cols = base_bf16.shape
    n = rows * cols
    a64, b64 = a.double(), b.double()
    qb, rb = torch.linalg.qr(b64)
    qa, ra = torch.linalg.qr(a64.T)
    core = (rb @ ra.T) * scale  # delta = qb @ core @ qa.T
    names = ("ours", "rtn")
    err_full = {}
    for name in names:
        buffer = ERR_BUFFERS.get((name, rows, cols))
        if buffer is None:
            buffer = ERR_BUFFERS[(name, rows, cols)] = torch.empty(rows, cols)
        err_full[name] = buffer
    acc = {name: dict(cc=0.0, cd=0.0, ee=0.0, esum=0.0, changed=0, max_err=0.0) for name in names}
    inside = {name: torch.zeros(core.shape, dtype=F64) for name in names}
    dd = bb = xx = ss = 0.0
    max_abs_delta, zeros, samples = 0.0, 0, []
    for i in range(0, rows, ROWS):
        j = min(i + ROWS, rows)
        base = base_bf16[i:j].double()
        delta = (b64[i:j] @ a64) * scale
        exact = base + delta
        step = bf16_step(exact)
        dd += float((delta * delta).sum())
        bb += float((base * base).sum())
        xx += float((exact * exact).sum())
        ss += float((step * step).sum())
        max_abs_delta = max(max_abs_delta, float(delta.abs().max()))
        zeros += int((base == 0).sum())
        samples.append((delta[:, ::13].abs() / bf16_step(base[:, ::13])).flatten())
        for name in names:
            merged = ours_bf16[i:j].double() if name == "ours" else exact.to(torch.bfloat16).double()
            change, err = merged - base, merged - exact
            stats = acc[name]
            stats["cc"] += float((change * change).sum())
            stats["cd"] += float((change * delta).sum())
            stats["ee"] += float((err * err).sum())
            stats["esum"] += float(err.sum())
            stats["changed"] += int((change != 0).sum())
            stats["max_err"] = max(stats["max_err"], float((err.abs() / step).max()))
            inside[name] += qb[i:j].T @ (err @ qa)  # the error's part inside the adapter's row and column space
            err_full[name][i:j] = err
    rms_step = math.sqrt(ss / n)
    quantum = rms_step / math.sqrt(12.0)  # what storing any fp32 weight in bf16 costs (nearest rounding)
    singular = torch.linalg.svdvals(core)
    core_norm = float(core.norm())
    ratio = torch.cat(samples)
    row = {
        "key": key,
        "shape": [rows, cols],
        "rank": a.shape[0],
        "scale": scale,
        "sha": sha(ours_bf16),
        "rms_base": math.sqrt(bb / n),
        "rms_delta": math.sqrt(dd / n),
        "max_abs_delta": max_abs_delta,
        "rms_step": rms_step,
        "zeros_in_base": zeros,
        "median_delta_in_steps": float(ratio.median()),
        "share_delta_under_half_step": float((ratio < 0.5).double().mean()),
        "share_delta_under_tenth_step": float((ratio < 0.1).double().mean()),
        "fro_delta": math.sqrt(dd),
        "fro_delta_from_factors": core_norm,
        "sigma1_delta": float(singular[0]),
        "sigma_median_delta": float(singular[len(singular) // 2]),
        "effective_rank_delta": float(singular.sum() ** 2 / (singular**2).sum()),
    }
    for name in names:
        stats = acc[name]
        seen = core + inside[name]
        sigma1_err = top_singular(err_full[name]) if name == "ours" else None
        row[name] = {
            # how [merged - base] relates to the exact delta
            "cos": stats["cd"] / math.sqrt(stats["cc"] * dd) if stats["cc"] > 0 else 0.0,
            "norm_ratio": math.sqrt(stats["cc"] / dd),
            "share": stats["cd"] / dd,
            "changed": stats["changed"] / n,
            # the error against the exact merged weight
            "rms_err": math.sqrt(stats["ee"] / n),
            "err_over_delta": math.sqrt(stats["ee"] / dd),
            "err_over_weight": math.sqrt(stats["ee"] / xx),
            "err_over_quantum": math.sqrt(stats["ee"] / n) / quantum,
            "bias_in_steps": stats["esum"] / n / rms_step,
            "max_err_in_steps": stats["max_err"],
            # the error against the adapter's own directions
            "sigma1_err": sigma1_err,
            "sigma1_err_over_sigma1_delta": None if sigma1_err is None else sigma1_err / row["sigma1_delta"],
            "err_inside_over_delta": float(inside[name].norm()) / core_norm,
            "sigma1_err_inside_over_sigma1_delta": float(torch.linalg.svdvals(inside[name])[0]) / row["sigma1_delta"],
            "cos_inside": float((seen * core).sum() / (seen.norm() * core_norm)),
            "share_inside": float((seen * core).sum()) / core_norm**2,
        }
    row["seconds"] = round(time.time() - started, 2)
    out.write(json.dumps(row) + "\n")
    out.flush()


def main():
    stub = object.__new__(turbo.MiniMaxH3TurboPipeline)
    stub.lora_path = Path(adapter_path)
    stub.lora_strength = 1.0
    stub.transformer_subfolder = "transformer"
    stub.hyperflow = object() if kind == "hyperflow" else None
    stub.merged_targets = None

    handle = safe_open(adapter_path, framework="pt", device="cpu")
    pairs = official_pairs(handle)
    seen = []
    with open(out_path, "w") as out:

        def on_set(key, base, merged):
            if LIMIT and len(seen) >= LIMIT:
                raise StopEarly
            seen.append(key)
            if merged.dtype != torch.bfloat16 or base.dtype != torch.bfloat16:
                raise TypeError(f"{key}: base {base.dtype}, merged {merged.dtype}")
            if mode == "hash":
                out.write(json.dumps({"key": key, "sha": sha(merged)}) + "\n")
                out.flush()
                if key in KEEP:  # kept for the comparison with the cached device tensors
                    keep_dir = Path(out_path + ".keep")
                    keep_dir.mkdir(exist_ok=True)
                    torch.save({"merged": merged.clone(), "base": base.clone()}, keep_dir / f"{key}.pt")
                if kind in DUMP:  # every weight the loader hands over, for the A/B's second arm (ab1135.py)
                    dump_dir = Path(out_path).parent / f"ours-{kind}"
                    dump_dir.mkdir(exist_ok=True)
                    torch.save(merged.clone(), dump_dir / f".{key}.pt.tmp")
                    os.replace(dump_dir / f".{key}.pt.tmp", dump_dir / f"{key}.pt")
                return
            a_key, b_key, scale = pairs[key]
            measure(key, base, merged, handle.get_tensor(a_key), handle.get_tensor(b_key), scale, out)

        original = MiniMaxH3Pipeline._read_safetensors
        MiniMaxH3Pipeline._read_safetensors = lambda self, subfolder: LazyState(on_set)
        try:
            turbo.MiniMaxH3TurboPipeline._read_safetensors(stub, "transformer")
        except StopEarly:
            print("stopped early after", LIMIT, "weights (smoke run)", flush=True)
        finally:
            MiniMaxH3Pipeline._read_safetensors = original

        host = [key for key in pairs if key.startswith(turbo.HYPERFLOW_HOST_PREFIXES)] if kind == "hyperflow" else []
        missing = sorted(set(pairs) - set(seen) - set(host))
        extra = sorted(set(seen) - set(pairs))
        summary = {"summary": True, "merged_targets": stub.merged_targets, "official_pairs": len(pairs),
                   "host_fp32_targets": len(host), "official_not_merged": missing[:5], "merged_not_official": extra[:5]}

        if kind == "hyperflow" and mode == "measure":
            # the two time embedders stay float32 on the device: the pipeline's own fusion against the exact sum
            stub.weights_dir = base_dir.parent
            states = turbo.MiniMaxH3TurboPipeline._fused_time_embedder_states(stub)
            worst = 0.0
            for prefix in turbo.HYPERFLOW_HOST_PREFIXES:
                for name in turbo._TIME_EMBEDDER_KEYS:
                    with safe_open(
                        str(base_dir / LazyState(None).weight_map[f"time_embedder.{name}"]), framework="pt", device="cpu"
                    ) as base_handle:
                        base = base_handle.get_tensor(f"time_embedder.{name}")
                    exact = base.double()
                    entry = {"host_key": f"{prefix}{name}", "base_dtype": str(base.dtype),
                             "ours_dtype": str(states[prefix.rstrip(".")][name].dtype)}
                    if name.endswith("weight"):
                        a_key, b_key, scale = pairs[f"{prefix}{name}"]
                        delta = (handle.get_tensor(b_key).double() @ handle.get_tensor(a_key).double()) * scale
                        exact = exact + delta
                        entry["delta_over_weight"] = float(delta.norm() / base.double().norm())
                    err = states[prefix.rstrip(".")][name].double() - exact
                    entry["rel_err"] = float(err.norm() / exact.norm())
                    if name.endswith("weight"):
                        entry["err_over_delta"] = float(err.norm() / delta.norm())
                    worst = max(worst, entry["rel_err"])
                    out.write(json.dumps(entry) + "\n")
            summary["host_fp32_worst_rel_err"] = worst
        out.write(json.dumps(summary) + "\n")
    print("done", mode, kind, len(seen), "weights", flush=True)


main()
