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
MESH_B = 4  # the drafter's lane count (LockstepDrafter: 8 rows per lane in a 32-row tile)


def check_config(B: int, K: int) -> None:
    """F-6: what the real drafter serves (``dfl.iface.K_SET``, B = 4); the adapter would otherwise build and fail at the first draft."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    if int(B) != MESH_B:
        raise ValueError(f"the Dflash2 drafter serves B = {MESH_B} lanes, this server has B = {B}")
    if int(K) not in iface.K_SET:
        raise ValueError(f"QWEN4_DFL_K={K}: the drafter serves K in {iface.K_SET} (one W = 8 draft, truncated)")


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


def attach(model, mesh, driver, B: int, K: int, env=None):
    """-> (ServeDrafter, DraftCarry): the drafter, the hook armed, the carry for ``_make_prefix(draft=)``."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.carry import DraftCarry

    drafter = build_drafter(model, mesh, B, K, env)
    arm_prefill_hook(driver, drafter, mesh)
    return drafter, DraftCarry(drafter.dr)
