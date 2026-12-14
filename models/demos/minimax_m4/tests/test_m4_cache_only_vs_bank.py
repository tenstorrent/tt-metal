# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: cache-only MoE FFN load (M4_WCACHE_CACHE_ONLY=1) is bit-identical to the bank path.

Builds layer M4_VERIFY_LAYER (default 4) twice on one 8-chip ring:
  A  bank path, no cache: routed experts from the N=0 ExpertBank, every weight converted fresh (cache_path=None)
  B  cache-only: an EMPTY FFN state_dict, every tilized FFN weight loaded from the run's wcache
     (M4_VERIFY_WCACHE/layer<L>, which must carry the .complete marker). B's weights refuse routed-expert draws,
     so the test fails if B touches the bank / m4ref at all.
Then checks (1) every device tensor reachable from the two FFN modules is identical per device, and (2) the two FFNs
give byte-identical outputs on the same input (all tokens, most experts hit).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.reference.deepseek_v3_config import DeepSeekV3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import moe_fabric_payload, torus_y_device_params
from models.demos.minimax_m4.reference.golden import load_config
from models.demos.minimax_m4.reference.weights_source import SYNTHETIC
from models.demos.minimax_m4.tt.expert_bank import BankedSyntheticM4Weights, wcache_layer_complete
from models.demos.minimax_m4.tt.layer import M4PrefillLayer

SEED = 51
LAYER = int(os.getenv("M4_VERIFY_LAYER", "4"))
WCACHE = os.getenv("M4_VERIFY_WCACHE", "/scratch/handrews/m4-prefill/wcache-full-d0/minimax_m4_seed51_8x1")


class _NoRoutedDraws(BankedSyntheticM4Weights):
    def ffn_expert(self, layer, prefix, expert=0):
        if prefix == "routed_" or prefix == "shared_":
            raise AssertionError(f"cache-only path drew {prefix}expert {expert} of L{layer}")
        return super().ffn_expert(layer, prefix, expert)

    def router(self, layer):
        if self.cfg.is_moe(layer):
            raise AssertionError(f"cache-only path read the router of L{layer}")
        return super().router(layer)


def _tensors(obj, path="ffn", seen=None, out=None, depth=0):
    """{path: ttnn.Tensor} for every device tensor reachable from obj's attributes (lists / tuples / dicts too)."""
    seen = set() if seen is None else seen
    out = {} if out is None else out
    if id(obj) in seen or depth > 8:
        return out
    seen.add(id(obj))
    if isinstance(obj, ttnn.Tensor):
        out[path] = obj
        return out
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _tensors(v, f"{path}[{i}]", seen, out, depth + 1)
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _tensors(v, f"{path}[{k!r}]", seen, out, depth + 1)
        return out
    d = getattr(obj, "__dict__", None)
    if d and type(obj).__module__.startswith(("models.", "ttnn")):
        for k, v in d.items():
            if k in ("mesh_device", "device", "mesh", "ccl_manager", "ccl", "mesh_config"):
                continue
            _tensors(v, f"{path}.{k}", seen, out, depth + 1)
    return out


def _same(a: ttnn.Tensor, b: ttnn.Tensor) -> bool:
    if a.dtype != b.dtype or a.layout != b.layout or tuple(a.shape) != tuple(b.shape):
        return False
    for da, db in zip(ttnn.get_device_tensors(a), ttnn.get_device_tensors(b)):
        if not torch.equal(ttnn.to_torch(da), ttnn.to_torch(db)):
            return False
    return True


ADDRESS_TABLE_SUFFIX = "weight_address_table"


def compare_ffn_tensors(ta: dict, tb: dict, same) -> tuple[list, list]:
    """(address-table keys, differing keys) of two FFNs' device tensors. Host-only; unit-tested on CPU.

    weight_address_table holds each expert buffer's DRAM base address (routed_expert_weight_address_table): A and B
    are two live copies, so their tables must differ and are excluded. Byte-identical outputs cover it functionally.
    Verified on silicon 2026-12-13 (reports/07 section 6): 155/156 identical, the 156th the address table.
    """
    assert ta.keys() == tb.keys(), "tensor sets differ"
    addr = [k for k in ta if k.endswith(ADDRESS_TABLE_SUFFIX)]
    assert addr, "expected the routed-expert weight address table"
    bad = [k for k in ta if k not in addr and not same(ta[k], tb[k])]
    return addr, bad


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=moe_fabric_payload(DeepSeekV3Config)),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        )
    ],
    indirect=True,
)
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(5400)
def test_m4_cache_only_vs_bank(mesh_device, device_params, m4_weights_mode):
    if m4_weights_mode != SYNTHETIC:
        pytest.skip("synthetic-only: the expert bank / N=0 wcache path does not exist for real weights")
    assert os.getenv("M4_SYNTHETIC_DISTINCT_EXPERTS", "0") == "0", "verifies the N=0 wcache"
    assert wcache_layer_complete(f"{WCACHE}/layer{LAYER}"), f"{WCACHE}/layer{LAYER} has no .complete marker"
    cfg = load_config()
    assert cfg.is_moe(LAYER)
    sp = mesh_device.shape[0]
    total = 4096
    t = total // sp

    os.environ.pop("M4_WCACHE_CACHE_ONLY", None)
    wa = BankedSyntheticM4Weights(cfg, seed=SEED, layers=[LAYER])  # builds / reuses the N=0 bank for LAYER
    A = M4PrefillLayer(
        mesh_device,
        cfg,
        wa,
        LAYER,
        seq_len_per_chip=t,
        num_links=1,
        expert_weight_dtype=ttnn.bfloat4_b,
        cache_path=None,
    )
    logger.info("[verify] A built (bank path, fresh conversion, no cache)")

    os.environ["M4_WCACHE_CACHE_ONLY"] = "1"
    try:
        wb = _NoRoutedDraws(cfg, seed=SEED, layers=[])
        B = M4PrefillLayer(
            mesh_device,
            cfg,
            wb,
            LAYER,
            seq_len_per_chip=t,
            num_links=1,
            expert_weight_dtype=ttnn.bfloat4_b,
            cache_path=WCACHE,
        )
    finally:
        os.environ.pop("M4_WCACHE_CACHE_ONLY", None)
    logger.info("[verify] B built (cache-only; no expert / router draws)")

    ta, tb = _tensors(A.ffn), _tensors(B.ffn)
    logger.info(f"[verify] device tensors: A {len(ta)}, B {len(tb)}")
    assert (
        ta.keys() == tb.keys()
    ), f"tensor sets differ: only A {sorted(set(ta) - set(tb))[:5]} only B {sorted(set(tb) - set(ta))[:5]}"
    addr, bad = compare_ffn_tensors(ta, tb, _same)
    logger.info(f"[verify] {len(ta) - len(bad)}/{len(ta)} device tensors identical; differing: {bad[:8]}")

    g = torch.Generator().manual_seed(87)
    h = torch.randn(total, cfg.hidden, generator=g).bfloat16()
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_device.shape, dims=(0, None))
    outs = []
    for L in (A, B):
        th = ttnn.from_torch(
            h.reshape(sp, 1, t, -1),
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
        )
        n = ttnn.multiply(ttnn.rms_norm(th, epsilon=cfg.eps), L.ffn_gain)
        y = L.ffn(n)
        ttnn.synchronize_device(mesh_device)
        outs.append(
            ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1)))
        )
    same_out = torch.equal(outs[0], outs[1])
    logger.info(
        f"[verify] FFN outputs byte-identical: {same_out} (max |diff| {(outs[0].float() - outs[1].float()).abs().max().item():.3e})"
    )
    print(
        f"CACHE_ONLY_VERIFY L{LAYER}: tensors {len(ta) - len(addr) - len(bad)}/{len(ta) - len(addr)} identical "
        f"(excl. {len(addr)} address table), outputs identical={same_out}"
    )
    assert not bad, f"{len(bad)} device tensors differ: {bad[:8]}"
    assert same_out, "FFN outputs differ between bank path and cache-only"
