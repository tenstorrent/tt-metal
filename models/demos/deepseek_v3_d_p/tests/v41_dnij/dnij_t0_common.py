# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_cpu_stub.install() must run before the code under test is imported)
"""Shared T0 helpers of the dnij port tests (DS41F-0183): importing this module installs the CPU stub first.

A V4.1-Flash-1017 config, deterministic golden rows, the ring's chip-major map (tt-blaze deepseek_v4_1_flash_4_GLX/
kv_migration.py: index block j of 8 x DSV41_INDEXER_SHARD_ROWS rows to chip j % 2; unified row R to chip (R // 8) % 2 at
local (R // 16) 8 + R % 8) written from the ring's rule, not from kv_export's, and a stub-backed V41KvExport."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dnij_cpu_stub as stub  # noqa: E402

ttnn = stub.install()

import pytest  # noqa: E402
import torch  # noqa: E402

from models.demos.common.prefill import prefix_reuse  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41 import kv_export  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config  # noqa: E402

M29, L30, D28 = prefix_reuse.MARKED_FLAG, prefix_reuse.LAST_CHUNK_FLAG, prefix_reuse.DECODER_CHUNK_FLAG
CHUNK = 5120
SOURCES = {2: 2, 8: 2, 14: 2, 20: 1}  # KV source -> compress ratio (the 1017 checkpoint)
WIN, ENT, KEY = 1, 2, 3  # golden salts


# ---- a V4.1-Flash-1017 config (its inference/config.json role lists; the dims the export does not read are placeholders) --
def cfg_1017() -> V41Config:
    return V41Config(
        dim=4096,
        n_layers=40,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1024,
        o_lora_rank=1024,
        o_groups=8,
        n_routed_experts=256,
        n_activated_experts=6,
        moe_inter_dim=2048,
        route_scale=1.0,
        score_func="sqrtsoftplus",
        swiglu_limit=10.0,
        window_size=128,
        compress_ratios=tuple([0, 0] + [2] * 18 + [1] * 20),
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer=20,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=512,
        rope_theta=10000.0,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        beta_fast=32,
        beta_slow=1,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        norm_eps=1e-6,
        vocab_size=129280,
        engram_layer_ids=(1, 14),
    )


CFG = cfg_1017()


def golden(salt: int, layer: int, pos, width: int) -> torch.Tensor:
    """Deterministic bf16-exact rows [len(pos), width] of (kind, layer, position): k / 64, |k| <= 127."""
    pos = torch.as_tensor(pos, dtype=torch.int64).reshape(-1)
    d = torch.arange(width, dtype=torch.int64)
    h = (salt * 1000003 + layer * 7919) + pos[:, None] * 104729 + d[None, :] * 65537
    k = (h * 2654435761) % 4294967291 % 255 - 127
    return (k.to(torch.float32) / 64).to(torch.bfloat16)


# ---- the ring's chip-major map (independent of kv_export) --------------------------------------------------------------
def ring_unified_row(chip: int, local: int) -> int:
    """The unified row R the ring keeps at (chip, local): R // 8 % 2 == chip and (R // 16) 8 + R % 8 == local."""
    return (local // 8) * 16 + chip * 8 + local % 8


def ring_key_index(chip: int, local: int, ic: int) -> int:
    """The index key w the ring keeps at (chip, local): block j = w // ic on chip j % 2, local (w // 2 ic) ic + w % ic."""
    return (local // ic) * 2 * ic + chip * ic + local % ic


def ring_key_home(w: int, ic: int) -> tuple:
    return (w // ic) % 2, (w // (2 * ic)) * ic + w % ic


def ring_entry_home(w: int) -> tuple:
    R = 256 + w
    return (R // 8) % 2, (R // 16) * 8 + R % 8 - 128  # (local entry row: the window takes local rows [0, 128) a chip)


@pytest.fixture
def cp2(monkeypatch):
    monkeypatch.setenv("V41_EXPORT_CP2", "1")
    monkeypatch.setenv("V41_EXPORT_IDX_SHARD", "64")  # ic = 512 (the 256k / 1M recipes)
    monkeypatch.delenv("V41_EXPORT_CP2_IDX", raising=False)
    monkeypatch.delenv("V41_EXPORT_CP2_POSITIONS", raising=False)
    return 512


@pytest.fixture
def plain(monkeypatch):
    monkeypatch.delenv("V41_EXPORT_CP2", raising=False)


def export_for(S: int, users: int = 1, decoder: bool = True):
    return kv_export.allocate_v41_kv_export(
        stub.MESH, CFG, max_seq_len=S, num_users=users, mesh_shape=(8, 4), sp_axis=0, decoder=decoder
    )


def tile(x: torch.Tensor, dtype=ttnn.bfloat16):
    return stub.FakeTensor(x[None, None].clone(), dtype, ttnn.TILE_LAYOUT)


GOOD_SETTINGS = {  # their settings the port needs (runtime.check_settings)
    "DECODER_SKIP": "exact",
    "SKIP_TAIL_START": "end",
    "KV_BLOCK_SIZE": 128,
    "WINDOW_KV_KEEP": "snapshot128",
    "CKV_FORMAT": "bf16",
    "PACKED": "off",
}
