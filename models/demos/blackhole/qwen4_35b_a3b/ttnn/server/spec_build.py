# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-S F-3 / F-6 (SERVE_SPEC_DESIGN.md): the device side of ``QWEN4_DFL_K >= 2`` in ``Qwen4MTPForCausalLM._build``: the mesh drafter on the model's own 1 x 4 mesh (the g2_run ``build_mesh`` recipe), the per-chunk prefill hook armed
through ``ops.g0_tap``, and the ring record carry for the prefix store.  NOT host-executable (it builds device tensors): ``check_config`` is host-tested, the rest is first run in the smoke window.

    QWEN4_DRAFT_ROOT=<dir>        the Dflash2 draft checkpoint (config.json + model.safetensors; ``/home/ttuser/ssinghal/qwen4_program/g0/draft``)           REQUIRED
    QWEN4_DRAFT_TARGET=<dir>      the target's HF snapshot dir (model.safetensors.index.json) the lm_head rows are read from; default: the local HF cache snapshot of Qwen/Qwen4-35B-A3B
    QWEN4_DRAFT_TRACE=0           eager drafter (first boot / bisect; D ~14 ms instead of 5.1)
    QWEN4_DRAFT_MERGE=host|dev|check   the top-16 merge (default host: the measured one)
    QWEN4_DRAFT_FUSED=v3          the FusedOpts spec (g2_run's default)
"""

from __future__ import annotations

import glob
import json
import os

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import serve_drafter as sd

HF_SNAPSHOTS = "~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*"  # a local read of the cached files: no login, no network


def lane_rows(B: int) -> int:
    """Block rows per lane the drafter builds at ``B`` lanes: K-E's rule (D-760, ``build_mesh_drafter(lane_rows=)``): 8 at B <= 4, else 32 // B (B = 8: 4, B = 16: 2), once the drafter takes ``lane_rows``; a drafter without it builds 8 rows per lane (B <= 4)."""
    import inspect

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter

    if "lane_rows" not in inspect.signature(build_mesh_drafter).parameters:
        return 8
    return 8 if int(B) <= 4 else 32 // int(B)


def check_config(B: int, K: int) -> None:
    """What the served spec round can run (D-759: B = 4 | 8 | 16): ``(B, K)`` must be a compiled verify geometry (``dfl.iface.SERVED``, K-H's table: B x (K + 1) <= 32 rows and users per pair x W <= 16 QSA lanes) AND the drafter must fit B lanes
    of ``lane_rows(B)`` rows in its own 32-row tile.  Both are read, not copied: when K-H adds (16, 1) to ``SERVED`` and the drafter takes ``lane_rows`` (K-E D-760) the refusal lifts by itself; until then the message names the missing piece (the adapter would otherwise build and fail at the first draft).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    B, K = int(B), int(K)
    if (
        B,
        K,
    ) not in iface.served_pairs():  # K-V: SERVED + the QWEN4_K7_ROWS pairs; the drafter guard below still refuses K > lane_rows - 1 until the multi-tile drafter (K-E) lands
        raise ValueError(
            f"B = {B}, QWEN4_DFL_K={K}: not a compiled verify geometry; served (B, K): {iface.served_pairs()} (K-H: iface.SERVED; B x (K + 1) <= {iface.TILE_ROWS} rows)"
        )
    rows = lane_rows(B)
    if B * rows > iface.TILE_ROWS or K > rows - 1:
        raise ValueError(
            f"B = {B}, K = {K}: the drafter builds {rows} block rows per lane = {B * rows} rows (tile {iface.TILE_ROWS}) and serves K <= {rows - 1} (K-E D-760: build_mesh_drafter(lane_rows=) = 32 // B; today's drafter has no lane_rows: B <= 4)"
        )


def check_boot(B: int, K: int, env=None) -> None:
    """Everything the drafter needs that can be refused BEFORE the model is built (a missing checkpoint dir after a 60-minute cold boot is the expensive way to learn it): B / K, the checkpoint dir, the tap slots."""
    env = os.environ if env is None else env
    check_config(B, K)
    root = sd.draft_root(env)
    if not (os.path.isfile(f"{root}/config.json") and os.path.isfile(f"{root}/model.safetensors")):
        raise ValueError(f"{sd.ENV_ROOT}={root}: config.json / model.safetensors not found")
    if env.get("QWEN4_DFL_TAPS") != "1":
        raise ValueError(
            "QWEN4_DFL_TAPS=1 is required with QWEN4_DFL_K (the drafter reads the verify's persistent tap slots; they are allocated at model build)"
        )


def load_head(snapshot: str | None = None):
    """The target's lm_head rows [vocab, hidden] bf16, streamed out of the safetensors shard (anonymous memory: an mmap'd view hangs ttnn.from_torch)."""
    from safetensors import safe_open

    snap = snapshot or sorted(glob.glob(os.path.expanduser(HF_SNAPSHOTS)))[0]
    shard = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]["lm_head.weight"]
    with safe_open(f"{snap}/{shard}", "pt") as f:
        return f.get_tensor("lm_head.weight").clone()


def build_drafter(model, mesh, B: int, K: int, env=None) -> sd.ServeDrafter:
    """The ``MeshDrafter`` (SPMD rank on ``mesh``, the model's embedding table shared) behind a ``ServeDrafter``.  Allocates every persistent tensor now: call it BEFORE the first trace capture."""
    env = os.environ if env is None else env
    check_config(B, K)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import FusedOpts
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw

    root = sd.draft_root(env)
    trace = str(env.get(sd.ENV_TRACE, "1")) != "0"
    dr = build_mesh_drafter(
        mesh, load_raw(root), DraftConfig.from_json(root), model.parts.emb.table, load_head(env.get("QWEN4_DRAFT_TARGET") or None),
        tp=4, B=B, opts=FusedOpts.from_spec(env.get("QWEN4_DRAFT_FUSED", "v3")), spmd=True, trace=trace, warm=2, ks=(K,), merge=env.get("QWEN4_DRAFT_MERGE", "host"),
    )  # fmt: skip
    return sd.ServeDrafter(dr, B, K)


def arm_prefill_hook(driver, drafter, mesh) -> None:
    """``ops.g0_tap = DraftChunkHook``: the prefill taps (layers 19 / 23 / 27 / 31 / 35) of every chunk go to the ring at the chunk's end (``sp4.chunk_body`` calls begin / a / b / end_chunk)."""
    import torch

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook_chunk import DraftChunkHook

    ops = driver.backend.views[0]
    io = ops.io
    ops.g0_tap = DraftChunkHook(
        drafter.dr,
        read_all=lambda t: torch.cat([io.read(t, d) for d in range(io.k)], dim=2),
        to_device=lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG),
    )  # fmt: skip
    ops.g0_tap.sync = (
        io.sync
    )  # QWEN4_PREFILL_TRACE=1 only: drain the queue before a tap read to time the transfer alone


def attach(model, mesh, driver, B: int, K: int, env=None):
    """-> (ServeDrafter, DraftCarry): the drafter, the hook armed, the carry for ``_make_prefix(draft=)``."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.carry import DraftCarry

    drafter = build_drafter(model, mesh, B, K, env)
    arm_prefill_hook(driver, drafter, mesh)
    return drafter, DraftCarry(drafter.dr)
