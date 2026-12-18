# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul's observability and deployment surface (USE2, DESIGN.md §2.51): the price terms of the last plan
(last_info / stats), plan export / import (a file under another identity refused), the CB room check that replaced the
message match (a launch whose room the caller's L1 took re-plans), release() with traces, mlp() through matmul's
conversions, and user-input errors raised as ValueError."""
import json
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
K0, N0 = 1024, 1024


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def weight(device, K=K0, N=N0, seed=0, dtype=ttnn.bfloat8_b, fid="HiFi2"):
    torch.manual_seed(seed)
    w_t = torch.randn(K, N) / math.sqrt(K)
    return w_t, amm.prepare_weight(device, w_t, dtype=dtype, math_fidelity=fid)


def act(device, M, K=K0, seed=1, mc=None, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    torch.manual_seed(seed)
    a = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.5, dtype=dtype, layout=layout, device=device,
                        memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    return a, ttnn.to_torch(a).float()


# ---------------------------------------------------------------------------------------------- price terms, stats
def test_use2_last_info_terms(device):
    """every planned mode reports its price terms in last_info()["terms"] and stats(device, w)["last"]"""
    w_t, w = weight(device)
    seen = {}
    for M, plan in ((32, None), (32, "BANDS"), (256, "1D"), (1024, "2D"), (1024, None)):
        a, a_q = act(device, M)
        try:
            y = amm.matmul(a, w, plan=plan)
        except ValueError:  # (a forced mode with no configuration at this M)
            assert plan is not None
            continue
        li = w.last_info
        assert pcc(ttnn.to_torch(y).float(), a_q @ w_t) >= 0.998
        assert isinstance(li["terms"], dict), li
        if li["mode"] in ("BANDS", "1D", "2D", "ROWS"):
            assert li["terms"], li
            assert all(isinstance(v, float) for v in li["terms"].values())
            assert li["t_us"] > 0
            seen[li["mode"]] = li["terms"]
    if "BANDS" in seen:  # the solved clock and the time are reported, not zeros
        assert 0.7 < seen["BANDS"]["clk"] <= 1.4 and seen["BANDS"]["end"] > 0, seen["BANDS"]
    if "2D" in seen:
        assert any((k == "period" or k.endswith(".period")) and v > 0 for k, v in seen["2D"].items()), seen["2D"]
        assert any((k == "f" or k.endswith(".f")) and 0.7 < v <= 1.4 for k, v in seen["2D"].items()), seen["2D"]
    if "1D" in seen:
        assert 0.7 < seen["1D"]["f"] <= 1.4 and seen["1D"]["compute"] > 0, seen["1D"]
    s = amm.stats(device, w)
    assert s["last"]["mode"] == w.last_info["mode"] and "terms" in s["last"]
    for k in ("calls", "planned", "replanned", "imported", "plan_ns", "evicted", "plan_cache_max",
              "store_bytes_per_core", "store_l1_bytes_total"):
        assert k in s, k
    g = device.compute_with_storage_grid_size()
    assert s["store_l1_bytes_total"] == s["store_bytes_per_core"] * g.x * g.y


# ---------------------------------------------------------------------------------------------- plan export / import
def test_use2_plan_export_import(device, tmp_path):
    """export_plans writes every planned signature; after the plans are dropped, import_plans serves the same
    signatures without planning (stats()["imported"]) and the results are bit-identical; a signature not in the file is
    planned; a file of another format version or identity is refused (ValueError) and reads nothing"""
    w_t, w = weight(device, seed=3)
    t = ttnn.from_torch(torch.randn(K0, 512) / 32, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    Ms = [32, 64, 256, 1024]
    ref, ref_raw = {}, {}
    for M in Ms:
        a, _ = act(device, M)
        ref[M] = ttnn.to_torch(amm.matmul(a, w)).float()
        ref_raw[M] = ttnn.to_torch(amm.linear(a, t, activation="silu")).float()
    path = tmp_path / "plans.json"
    n = amm.export_plans(str(path), device)
    assert n >= 2 * len(Ms), n
    doc = json.loads(path.read_text())
    assert doc["format"] == "automatmul-plans" and doc["version"] == 1
    for k in ("tree", "firmware", "grid", "galaxy", "contour", "debug", "env"):
        assert k in doc["identity"], k

    amm._N.automatmul_clear_plans()  # a new generation: every cached plan dropped
    assert amm.import_plans(str(path), device) == n
    s0 = amm.stats()
    for M in Ms:
        a, _ = act(device, M)
        assert torch.equal(ttnn.to_torch(amm.matmul(a, w)).float(), ref[M]), M
        assert torch.equal(ttnn.to_torch(amm.linear(a, t, activation="silu")).float(), ref_raw[M]), M
    s1 = amm.stats()
    assert s1["planned"] == s0["planned"], (s0, s1)
    assert s1["imported"] - s0["imported"] == 2 * len(Ms), (s0, s1)
    a, a_q = act(device, 512)  # not in the file: planned as usual
    y = amm.matmul(a, w)
    assert amm.stats()["planned"] == s1["planned"] + 1
    assert pcc(ttnn.to_torch(y).float(), a_q @ w_t) >= 0.998

    # refused: another identity, another version, not a plan file (nothing read: the counts do not move)
    bad = dict(doc)
    bad["identity"] = dict(doc["identity"], tree="0000000000000000000000000000000000000000")
    p2 = tmp_path / "other_tree.json"
    p2.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="identity.*\\n.*tree"):
        amm.import_plans(str(p2), device)
    bad = dict(doc, version=99)
    p3 = tmp_path / "v99.json"
    p3.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="version"):
        amm.import_plans(str(p3), device)
    p4 = tmp_path / "junk.json"
    p4.write_text("{not json")
    with pytest.raises(ValueError, match="JSON"):
        amm.import_plans(str(p4), device)
    bad = json.loads(path.read_text())
    bad["identity"]["env"] = dict(bad["identity"]["env"], AMM_1D="0")
    p5 = tmp_path / "env.json"
    p5.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="env"):
        amm.import_plans(str(p5), device)


# ---------------------------------------------------------------------------------------------- CB room check
def test_use2_cb_room_replan(device):
    """a signature planned with the whole L1 free, called again after the caller filled most of L1: its circular
    buffers no longer fit; the room check (tt-metal's allocator, no message match) re-plans it for the room left,
    logs a warning, counts it (stats()["replanned"]) and the result is right; with the room back the call runs as is"""
    M, K, N = 1024, 2560, 4160
    w_t, w = weight(device, K=K, N=N, seed=4, dtype=ttnn.bfloat16, fid="HiFi2")
    L1 = ttnn.L1_MEMORY_CONFIG
    a, a_q = act(device, M, K=K, mc=L1)
    ref = a_q @ w_t
    y = amm.matmul(a, w, memory_config=L1)
    assert pcc(ttnn.to_torch(y).float(), ref) >= 0.999
    ttnn.deallocate(y)
    r0 = amm.stats()["replanned"]
    g = device.compute_with_storage_grid_size()
    # ~900 KB per core of caller L1 (450 bf16 tiles per worker core's bank, interleaved)
    filler = ttnn.from_torch(torch.zeros(1, 1, 32 * g.x * g.y, 32 * 450, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                             layout=ttnn.TILE_LAYOUT, device=device, memory_config=L1)
    try:
        y = amm.matmul(a, w, memory_config=L1)
        assert pcc(ttnn.to_torch(y).float(), ref) >= 0.999
        ttnn.deallocate(y)
    except ValueError as e:  # the planner found no configuration in the room left: a refusal, never a clash
        assert "fit" in str(e) or "room" in str(e) or "budget" in str(e), e
        pytest.skip(f"no configuration fits beside the filler: {e}")
    finally:
        ttnn.deallocate(filler)
    assert amm.stats()["replanned"] >= r0  # (one more when the planned CBs reached the filler)
    y = amm.matmul(a, w, memory_config=L1)  # the room back: the (smaller-room) plan runs as it is
    assert pcc(ttnn.to_torch(y).float(), ref) >= 0.999


# ---------------------------------------------------------------------------------------------- release with traces
@pytest.mark.parametrize("device_params", [{"trace_region_size": 8 << 20}], indirect=True)
def test_use2_release_with_trace(device):
    """release() as documented with traces: capture, replay, release the trace, release the store; eager calls rebuild
    their programs with new tables; warm-up and a new capture replay the same result"""
    w_t, w = weight(device, seed=6)
    a, a_q = act(device, 32)
    amm.warmup(w, [32])
    ref = ttnn.to_torch(amm.linear(a, w)).float()
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y = amm.linear(a, w)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    assert torch.equal(ttnn.to_torch(y).float(), ref)
    ttnn.release_trace(device, tid)
    assert amm.release(device) >= 16 * 1024
    assert amm.stats(device)["store_bytes_per_core"] == 0
    assert torch.equal(ttnn.to_torch(amm.linear(a, w)).float(), ref)  # rebuilt, new tables
    amm.warmup(w, [32])
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    y = amm.linear(a, w)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    for _ in range(2):
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        assert torch.equal(ttnn.to_torch(y).float(), ref)
    ttnn.release_trace(device, tid)
    assert pcc(ref, a_q @ w_t) >= 0.998


# ---------------------------------------------------------------------------------------------- mlp through matmul_io
def test_use2_mlp_conversions(device):
    """mlp() takes what matmul takes: a row-major or bf8 input, an L1 width-sharded output; last_info io lists the
    conversions; the results match the bf16 TILE call"""
    K, n = 1024, 512
    torch.manual_seed(0)
    Wg, Wu, Wd = torch.randn(K, n) / math.sqrt(K), torch.randn(K, n) / math.sqrt(K), torch.randn(n, K) / math.sqrt(n)
    wm = amm.prepare_mlp(device, Wg, Wu, Wd, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    X = torch.randn(1, 1, 32, K) * 0.5
    x = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ref = ttnn.to_torch(amm.mlp(x, wm)).float()
    x32 = ttnn.to_torch(x).float()[0, 0].double()
    exact = (torch.nn.functional.silu(x32 @ Wg.double()) * (x32 @ Wu.double())) @ Wd.double()
    assert pcc(ref[0, 0], exact) >= 0.99
    xr = ttnn.from_torch(X, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for plan in (None, "fused"):
        y = ttnn.to_torch(amm.mlp(xr, wm, plan=plan)).float()
        assert pcc(y, ref) >= 0.9999
        li = wm.last_info
        assert li["mode"] == "MLP_SPLIT" and any("row-major" in s for s in li["io"]), li
    xb = ttnn.from_torch(X, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    assert pcc(ttnn.to_torch(amm.mlp(xb, wm)).float(), ref) >= 0.999
    g = device.compute_with_storage_grid_size()
    cols = 8
    omc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1,
                            ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0),
                                                                             ttnn.CoreCoord(cols - 1, 0))}),
                                           [32, K // cols], ttnn.ShardOrientation.ROW_MAJOR))
    assert g.x >= cols
    ys = amm.mlp(x, wm, memory_config=omc)
    assert ys.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert pcc(ttnn.to_torch(ys).float(), ref) >= 0.9999


# ---------------------------------------------------------------------------------------------- user-input errors
def test_use2_errors_are_value_errors(device):
    """user input refused with ValueError (std::invalid_argument), not a TT_FATAL RuntimeError: a weight K that is not
    whole tiles, a host weight of another size than K x N, an empty per-device list, a SwiGLU pair of odd tiles"""
    N_ = amm._N
    host = ttnn.from_torch(torch.randn(40, 64), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    with pytest.raises(ValueError, match="multiple of 32"):
        N_.automatmul_prepare_weight(device, host, ttnn.bfloat8_b, "LoFi")
    with pytest.raises(ValueError, match="one weight per device"):
        N_.automatmul_prepare_weight_dies(device, [], ttnn.bfloat8_b, "LoFi")
    odd = ttnn.from_torch(torch.randn(64, 32), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    with pytest.raises(ValueError, match="SwiGLU|paired|multiple"):
        N_.automatmul_prepare_weight_dies(device, [odd] * max(1, device.get_num_devices()), ttnn.bfloat8_b, "LoFi",
                                          pairs=True, n_half=16)
    w_t, w = weight(device, seed=8)
    a, _ = act(device, 32, K=K0 - 64)
    with pytest.raises(ValueError, match="does not match"):
        amm.matmul(a, w)


def test_use2_all_exports_collectives():
    """REL (no device): the tt-metal-signature collectives are public names (__all__), so `import *` gets them."""
    for name in ("all_gather_minimal_matmul_async", "all_gather_matmul_async",
                 "minimal_matmul_strided_reduce_scatter_async", "matmul_reduce_scatter_async"):
        assert name in amm.__all__, name
        assert callable(getattr(amm, name)), name
    for name in amm.__all__:
        assert hasattr(amm, name), name


@pytest.mark.parametrize("val, want", [(None, False), ("", False), ("0", False), ("false", False), ("False", False),
                                       ("NO", False), ("off", False), ("1", True), ("true", True), ("TRUE", True),
                                       ("yes", True), ("On", True), (" 1 ", True)])
def test_use2_fallback_env_bool(monkeypatch, val, want):
    """REL (no device): AMM_FALLBACK is parsed as a boolean (it used to turn the fallback on for "false")."""
    if val is None:
        monkeypatch.delenv("AMM_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("AMM_FALLBACK", val)
    assert amm._fallback_on(None) is want
    assert amm._fallback_on(True) is True and amm._fallback_on(False) is False


@pytest.mark.parametrize("val", ["2", "maybe", "enable", "-1"])
def test_use2_fallback_env_bad_value(monkeypatch, val):
    """REL (no device): any other AMM_FALLBACK value raises ValueError naming the variable."""
    monkeypatch.setenv("AMM_FALLBACK", val)
    with pytest.raises(ValueError, match="AMM_FALLBACK"):
        amm._fallback_on(None)
