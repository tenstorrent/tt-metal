# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Runtime helpers for the generated tier-1 per-op suite (``tests/tier1_ops/``).

``graph_case.py`` holds all case interpretation; this module supplies the model-agnostic pieces it
needs: torch<->ttnn conversion (single- and multi-device), random tensor data, and the PCC /
bit-exact assertions. As in the sibling suites (``panoptic_deeplab_ops``, ``qwen3_vl_ops``,
``gpt_oss_ops``) these are re-exported from the llama suite rather than duplicated.

Differences from the siblings:

* ``assert_pcc`` also checks the output's magnitude (from ``panoptic_deeplab_ops/op_utils.py``):
  PCC is blind to scale, so an op that drops a scalar would otherwise pass.
* ``device_shards`` reads a multi-device tensor back one device at a time, in mesh row-major
  order. Every case records PER-DEVICE shapes, so checks and goldens work per device instead of on
  an auto-composed global tensor (whose composition would have to be guessed).

The ``ttnn_mesh_device`` fixture comes from ``tests/conftest.py`` (it forwards every key of a dict
param except ``mesh_shape`` to ``open_mesh_device`` and opens a submesh when the system is
larger), ``reset_seeds`` from the repo-root ``conftest.py``.
"""

from __future__ import annotations

import os

import torch

import ttnn

from models.experimental.llama32_1b_quasar.tests.ops.op_utils import (  # noqa: F401
    assert_pcc as _assert_pcc_only,
    comp_pcc,
    from_tt,
    torch_rand,
)

# L1_SMALL the mesh is opened with. conv2d / pool / upsample / halo allocate their sliding-window
# config tensors there, and a device opened with the default l1_small_size=0 cannot run them. Same
# value as the panoptic-deeplab suite (PDL_L1_SMALL_SIZE). ``TIER1_OPS_L1_SMALL_SIZE`` overrides it.
L1_SMALL_SIZE = int(os.environ.get("TIER1_OPS_L1_SMALL_SIZE", 4 * 1024))


def num_devices(mesh_device) -> int:
    try:
        return int(mesh_device.get_num_devices())
    except Exception:
        shape = tuple(mesh_device.shape)
        return shape[0] * shape[1]


def device_shards(tt_tensor: ttnn.Tensor, mesh_device=None) -> list[torch.Tensor]:
    """One float32 torch tensor per device, mesh row-major order (a single entry on a 1x1 mesh)."""
    if mesh_device is None or num_devices(mesh_device) == 1:
        return [ttnn.to_torch(tt_tensor).float()]
    return [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(tt_tensor)]


def host(tt_tensor: ttnn.Tensor, mesh_device=None) -> torch.Tensor:
    """Device 0's view of ``tt_tensor`` as float32 (the whole tensor on a 1x1 mesh)."""
    return device_shards(tt_tensor, mesh_device)[0]


def assert_pcc(torch_ref: torch.Tensor, tt_out: ttnn.Tensor = None, *, pcc=0.99, mesh_device=None, got=None):
    """PCC against ``torch_ref`` plus a magnitude check (L2 norms within ``max(2%, 2 * (1 - pcc))``).

    ``got`` is an already-read-back torch tensor (one device's shard); otherwise ``tt_out`` is read
    back on device 0. Comparison is over the leading elements, so a tile-padded output lines up.
    """
    if got is None:
        got = host(tt_out, mesh_device)
        assert got.numel() >= torch_ref.numel(), f"output has {got.numel()} elements, expected >= {torch_ref.numel()}"
    _assert_pcc_only(torch_ref, pcc=pcc, host=got)

    n = min(got.numel(), torch_ref.numel())
    ref_flat, got_flat = torch_ref.float().reshape(-1)[:n], got.float().reshape(-1)[:n]
    keep = torch.isfinite(ref_flat)
    ref_norm, got_norm = ref_flat[keep].norm().item(), got_flat[keep].norm().item()
    tol = max(0.02, 2 * (1 - pcc))
    if ref_norm == 0:
        assert got_norm == 0, f"reference is all zeros but the output has L2 norm {got_norm:.4g}"
    else:
        ratio = got_norm / ref_norm
        assert abs(ratio - 1) <= tol, (
            f"output L2 norm is {ratio:.4f}x the reference's ({got_norm:.4g} vs {ref_norm:.4g}), "
            f"outside 1 +/- {tol:.3f}: the values correlate but have the wrong magnitude"
        )


def assert_exact(torch_ref: torch.Tensor, got: torch.Tensor, what: str = "output"):
    """Bit-exact comparison of one device's read-back against the reference (leading elements)."""
    ref = torch_ref.float()
    got = got.float()
    if got.shape != ref.shape and got.numel() >= ref.numel():
        got = got.reshape(-1)[: ref.numel()].reshape(ref.shape)
    assert got.shape == ref.shape, f"{what}: shape {tuple(got.shape)} != reference {tuple(ref.shape)}"
    same = (got == ref) | (torch.isnan(got) & torch.isnan(ref))
    if not bool(same.all()):
        diff = (got - ref).abs()
        diff = diff[torch.isfinite(diff)]
        raise AssertionError(
            f"{what}: value-preserving op changed data: {int((~same).sum())}/{ref.numel()} elements differ, "
            f"max|diff|={(diff.max().item() if diff.numel() else float('nan')):.6g}"
        )
