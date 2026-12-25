# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Vision tower vs HF fp32 (real weights, real images through the model's own processor path).

Per image set (min_pixels, dog_512, page_800x1100, max_pixels, batch2 = 2 images):
  test_vision_blocks: every block fed the HF block input; PCC of the block output >= 0.995 per image
      (also logs the PCC of the block's contribution, output - input, which the residual cannot hide).
  test_vision_tower: pixels -> merged 1024-d tokens on device; PCC >= 0.995 per image. Logs per-token
      cosine (min / p1 / p50), cosine of the mean-pooled tokens (the full-model tests gate pooled embeddings), the
      forward time and the peak DRAM sampled at every ttnn.deallocate in the forward.
Plus determinism (bit-identical repeat), the runtime fallback audit (no torch call and no
host<->device conversion inside VisionModel.forward) and a static AST scan of tt/vision.

Cost (P150a, warm caches): the whole file runs in about a minute; HF references are cached under
PPLX_REF_CACHE_DIR (the first run computes them on CPU: ~10 s for max_pixels, under 2 s for the rest).
"""

import ast
import time
from pathlib import Path

import pytest
import torch
from torch.overrides import TorchFunctionMode

import ttnn
from models.demos.pplx_embed_v2_context.tests.common import PCC_BAR, pcc, report
from models.demos.pplx_embed_v2_context.tests.vision_common import (
    VISION_SETS,
    format_token_metrics,
    from_device_patches,
    to_device_patches,
    token_metrics,
)
from models.demos.pplx_embed_v2_context.tt.vision.vision_model import VisionModel


@pytest.fixture(scope="module")
def vision_model(pplx_device, vision_cfg, vision_state):
    model = VisionModel.from_state_dict(vision_state, vision_cfg, pplx_device)
    model.load_device_weights()
    return model


@pytest.mark.parametrize("set_name", list(VISION_SETS))
def test_vision_blocks(set_name, vision_model, vision_reference_for, pplx_device):
    ref = vision_reference_for(VISION_SETS[set_name])
    inputs = vision_model.prepare_inputs(ref.pixel_values, ref.grid_thw)
    cos, sin = vision_model.rotary(inputs.rot_row, inputs.rot_col)
    split = ref.patches_per_image
    worst = 1.0
    for i, blk in enumerate(vision_model.blocks):
        x_in = ref.block_in(i)
        y = from_device_patches(
            blk(to_device_patches(x_in, inputs.segments, pplx_device), cos, sin, inputs, free_input=True),
            inputs.segments,
        )
        exp = ref.block_out[i]
        per_img = [pcc(a, b) for a, b in zip(torch.split(y, split), torch.split(exp, split))]
        delta = [
            pcc(a - c, b - c)
            for a, b, c in zip(torch.split(y, split), torch.split(exp, split), torch.split(x_in, split))
        ]
        worst = min(worst, *per_img)
        report(
            f"vision/{set_name}/block{i}",
            min(per_img),
            split,
            f"per_image={[round(v, 6) for v in per_img]} delta_pcc={[round(v, 6) for v in delta]} "
            f"max_abs={(y - exp).abs().max():.3e} ref_absmax={exp.abs().max():.1f}",
        )
    ttnn.deallocate(cos)
    ttnn.deallocate(sin)
    inputs.deallocate()
    assert worst >= PCC_BAR


def _forward_with_dram(model, inputs, device):
    peak = [0]
    dealloc = ttnn.deallocate

    def sampling_dealloc(t, *a, **k):
        v = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        peak[0] = max(peak[0], v.total_bytes_allocated_per_bank * v.num_banks)
        return dealloc(t, *a, **k)

    ttnn.deallocate = sampling_dealloc
    try:
        t0 = time.time()
        merged = model(inputs)
        ttnn.synchronize_device(device)
        secs = time.time() - t0
    finally:
        ttnn.deallocate = dealloc
    return merged, secs, peak[0]


@pytest.mark.parametrize("set_name", list(VISION_SETS))
def test_vision_tower(set_name, vision_model, vision_reference_for, pplx_device):
    ref = vision_reference_for(VISION_SETS[set_name])
    inputs = vision_model.prepare_inputs(ref.pixel_values, ref.grid_thw)
    merged, secs, peak = _forward_with_dram(vision_model, inputs, pplx_device)
    out = VisionModel.to_torch(merged, inputs)
    ttnn.deallocate(merged)
    rows = [token_metrics(o, r) for o, r in zip(out, ref.split_merged(ref.merged))]
    for name, grid, m in zip(ref.names, ref.grid_thw.tolist(), rows):
        report(
            f"vision/{set_name}/tower[{name} grid {grid[1]}x{grid[2]}]",
            m["pcc"],
            ref.patches_per_image,
            f"{format_token_metrics(m)} merged_tokens={grid[1] * grid[2] // 4}",
        )
    report(
        f"vision/{set_name}/tower_forward",
        min(m["pcc"] for m in rows),
        ref.patches_per_image,
        f"forward_s={secs:.2f} (incl. first-run compile of new shapes) peak_dram_gib={peak / 2**30:.3f}",
    )
    inputs.deallocate()
    assert min(m["pcc"] for m in rows) >= PCC_BAR


@pytest.mark.parametrize("set_name", ["page_800x1100", "batch2"])
def test_vision_tower_determinism(set_name, vision_model, vision_reference_for):
    ref = vision_reference_for(VISION_SETS[set_name])
    inputs = vision_model.prepare_inputs(ref.pixel_values, ref.grid_thw)
    runs = []
    for _ in range(2):
        m = vision_model(inputs)
        runs.append(torch.cat(VisionModel.to_torch(m, inputs)))
        ttnn.deallocate(m)
    inputs.deallocate()
    max_diff = (runs[0] - runs[1]).abs().max().item()
    report(
        f"vision/{set_name}/determinism",
        1.0 if torch.equal(*runs) else 0.0,
        ref.patches_per_image,
        f"max_diff={max_diff:.3e}",
    )
    assert torch.equal(*runs), f"repeat run differs, max diff {max_diff}"


class _TorchCallRecorder(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(getattr(func, "__name__", str(func)))
        return func(*args, **(kwargs or {}))


def test_vision_tower_fallback_audit(vision_model, vision_reference_for, monkeypatch):
    """Inputs are prepared and uploaded before, and read back after, the forward; inside it no torch
    function runs and no host<->device conversion happens. batch2 takes the multi-image path
    (per-image slices, padded-key bias)."""
    ref = vision_reference_for(VISION_SETS["batch2"])
    inputs = vision_model.prepare_inputs(ref.pixel_values, ref.grid_thw)
    ttnn.deallocate(vision_model(inputs))  # warm-up (weights are loaded, programs compiled)

    host_calls = []

    def spy(name, fn):
        def wrapped(*a, **k):
            host_calls.append(name)
            return fn(*a, **k)

        return wrapped

    for name in ("from_torch", "to_torch", "as_tensor"):
        monkeypatch.setattr(ttnn, name, spy(name, getattr(ttnn, name)))
    monkeypatch.setattr(ttnn.Tensor, "cpu", spy("Tensor.cpu", ttnn.Tensor.cpu))
    monkeypatch.setattr(ttnn.Tensor, "to_torch", spy("Tensor.to_torch", ttnn.Tensor.to_torch))
    rec = _TorchCallRecorder()
    with rec:
        out = vision_model(inputs)
    monkeypatch.undo()
    report(
        "vision/tower/fallback_audit",
        1.0 if not (rec.calls or host_calls) else 0.0,
        ref.patches_per_image,
        f"torch_calls={len(rec.calls)} host_conversions={len(host_calls)}",
    )
    assert not rec.calls, f"torch calls inside forward: {sorted(set(rec.calls))}"
    assert not host_calls, f"host conversions inside forward: {host_calls}"
    res = VisionModel.to_torch(out, inputs)
    inputs.deallocate()
    assert min(pcc(o, r) for o, r in zip(res, ref.split_merged(ref.merged))) >= PCC_BAR


# Functions allowed to touch torch / host conversion: setup (constructors, weight / table builders),
# host input prep and readback. Everything else in tt/vision (every forward) must not.
_ALLOWED_HOST_FUNCTIONS = {
    "from_state_dict",
    "from_weight",
    "from_config",
    "load_device_weights",
    "load_vision_config",
    "load_vision_state_dict",
    "split_hi_lo",
    "_table",
    "rotary_tables",
    "bilinear_indices_and_weights",
    "rotary_positions",
    "plan_segments",
    "build_vision_inputs",
    "up_idx",
    "up_tile",
    "unpack_merged",
    "unpack_patches",
    "pack_patches",
    "prepare_inputs",
    "to_torch",
}
_HOST_MARKERS = ("torch.", "from_torch", "to_torch", ".cpu(", "as_tensor")


def test_vision_static_scan():
    """AST scan of tt/vision/*.py: every function whose source mentions torch / host conversion is
    a setup or host boundary function."""
    root = Path(__file__).resolve().parents[2] / "tt" / "vision"
    offenders = {}
    for path in sorted(root.glob("*.py")):
        src = path.read_text()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = ast.get_source_segment(src, node) or ""
                # nested helpers are scanned on their own; strip their text from the parent
                for child in ast.walk(node):
                    if child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        body = body.replace(ast.get_source_segment(src, child) or "", "")
                if any(m in body for m in _HOST_MARKERS):
                    offenders.setdefault(node.name, []).append(path.name)
    report("vision/static_scan", 1.0, [], f"host-touching functions: {sorted(offenders)}")
    bad = {k: v for k, v in offenders.items() if k not in _ALLOWED_HOST_FUNCTIONS}
    assert not bad, f"torch / host conversion in non-setup functions: {bad}"
