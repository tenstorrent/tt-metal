# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""INT (tcheda/automatmul-int, DESIGN §4 INT-1): the feature combinations the ISR-7 + NAT-4 merge created and neither
branch ran on hardware. Accuracy against a torch fp32 reference (PCC and max abs error, on the input and weight as the
device holds them), and the route each case names checked on the C++ op's own record (last_info: mode, conversions):

  1. a fused bias (NAT) with a caller's bf16 Dst (ISR-7, compute_kernel_config fp32_dest_acc_en=False) on 2D and 1D (the
     bias scratch CB in the Dst's format) and BANDS (cb_part sized for the bias, in the Dst's format);
  2. a bf16 Dst on NAT-4's L1-weight, float32-weight, sub_device_id and transpose_a paths;
  3. ISR-7's two-VC 2D output writes (AMM_OUT_WVC, a DRAM output) on NAT's native 2D route over an L1-sharded input;
  4. a batched weight (NAT round 3) with a bf16-Dst request: the batched mode keeps its fp32 Dst, so the output equals
     the default (fp32 Dst) call bit for bit.

Every case's route was plan-checked device-free on the int tree (the C++ planner through fp_model/int/natcells; case 3
also through the since-removed Python planner) on the QB2 and Galaxy grids; CASES is a literal so that check reads it.
Small shapes: the file runs in a few minutes on one die."""
import math

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="automatmul targets Blackhole")

amm = ttnn.experimental.automatmul
TM = ttnn.TensorMemoryLayout
BT = ttnn.BufferType
RM = ttnn.ShardOrientation.ROW_MAJOR

# PCC floors as the suite: fp32 Dst 0.998 (test_automatmul_io PCC_OUT), bf16 Dst 0.995 (test_raw_bf16_dst). Max abs
# error as a fraction of max |ref|: a bf16 Dst accumulates K / 32 partial sums in bf16 (~0.02 of max |ref| at K 1024-2048
# in a torch model of it, 3x margin), an fp32 Dst only rounds the output (~0.004)
PCC_MIN = {True: 0.998, False: 0.995}
MAXABS_FRAC = {True: 0.02, False: 0.06}

# case -> what it runs. w: "prep" (prepare_weight, bf16 HiFi4), "dram_i" (a plain DRAM-interleaved ttnn weight),
# "dram_i_n1100" (interleaved, N tiles % 8 != 0: read tile by tile), "l1_i" / "l1_ws" (an L1 weight), "fp32_i" /
# "fp32_n1100" (a float32 weight), "batched" (a [1, B, K, N] weight). in: "dram" or "l1_ws" (8-core width shards).
# dst32: the caller's fp32_dest_acc_en. plan: the forced plan (None: the planner's), mode: the mode last_info must report.
CASES = {
    # 1. fused bias with a bf16 Dst
    "bias_2d_d16": dict(M=512, K=1024, N=1024, w="prep", bias=True, dst32=False, plan="2D", mode="2D"),
    "bias_1d_d16": dict(M=128, K=1024, N=1024, w="prep", bias=True, dst32=False, plan="1D", mode="1D"),
    "bias_bands_d16": dict(M=32, K=1024, N=1024, w="prep", bias=True, dst32=False, plan="P1c1k1", mode="BANDS"),
    "bias_bands_ks_d16": dict(M=32, K=1024, N=1024, w="prep", bias=True, dst32=False, plan="P1c1k2", mode="BANDS"),
    "bias_2d_d32": dict(M=512, K=1024, N=1024, w="prep", bias=True, dst32=True, plan="2D", mode="2D"),
    # 2. a bf16 Dst on NAT-4's paths
    "l1w_1d_d16": dict(M=32, K=1024, N=1100, w="l1_i", dst32=False, plan="1D", mode="1D"),
    "l1w_2d_d16": dict(M=512, K=1024, N=1100, w="l1_i", dst32=False, plan="2D", mode="2D"),
    "l1ws_2d_d16": dict(M=512, K=1024, N=1024, w="l1_ws", dst32=False, plan="2D", mode="2D"),
    "fp32w_2d_d16": dict(M=512, K=1024, N=1100, w="fp32_n1100", dst32=False, plan="2D", mode="2D"),
    "fp32w_1d_d16": dict(M=32, K=1024, N=1100, w="fp32_n1100", dst32=False, plan="1D", mode="1D"),
    "fp32w_strips_d16": dict(M=32, K=1024, N=1024, w="fp32_i", dst32=False, plan=None, mode=None),
    "subdev_2d_d16": dict(M=512, K=1024, N=1024, w="prep", sub=(0, 0, 7, 3), dst32=False, plan="2D", mode="2D"),
    "subdev_1d_d16": dict(M=32, K=1024, N=1100, w="dram_i_n1100", sub=(2, 2, 9, 7), dst32=False, plan="1D",
                          mode="1D"),
    "tra_2d_d16": dict(M=256, K=1024, N=1024, w="prep", tra=True, dst32=False, plan="2D", mode="2D"),
    "tra_1d_d16": dict(M=32, K=1024, N=1024, w="prep", tra=True, dst32=False, plan="1D", mode="1D"),
    # 3. AMM_OUT_WVC on the native sharded route, DRAM output (the planner's own pick: native 2D)
    "native_ws_dram_d32": dict(M=512, K=1024, N=1024, w="prep", **{"in": "l1_ws"}, dst32=True, plan=None, mode="2D"),
    "native_ws_dram_d16": dict(M=512, K=1024, N=1024, w="prep", **{"in": "l1_ws"}, dst32=False, plan=None, mode="2D"),
    # 4. a batched weight with a bf16-Dst request: fp32 accumulation
    "batched_d16": dict(M=32, K=512, N=256, B=8, w="batched", dst32=False, plan=None, mode=None),
}


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def ckc_of(device, fid, dst32):
    return ttnn.init_device_compute_kernel_config(device.arch(), math_fidelity=fid, math_approx_mode=False,
                                                  fp32_dest_acc_en=dst32, packer_l1_acc=True)


def make_weight(device, c):
    """-> (the weight passed to matmul, the fp32 reference weight [.., K, N] as the device holds it, fidelity)"""
    K, N = c["K"], c["N"]
    torch.manual_seed(0)
    if c["w"] == "prep":
        w_t = (torch.randn(K, N) / math.sqrt(K)).bfloat16().float()
        return amm.prepare_weight(device, w_t, dtype=ttnn.bfloat16, math_fidelity="HiFi4"), w_t, ttnn.MathFidelity.HiFi4
    if c["w"] == "batched":
        w_t = torch.randn(1, c["B"], K, N) / math.sqrt(K)
        t = ttnn.from_torch(w_t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
        return t, ttnn.to_torch(t).float(), ttnn.MathFidelity.HiFi4
    w_t = torch.randn(K, N) / math.sqrt(K)
    dt = ttnn.float32 if c["w"].startswith("fp32") else ttnn.bfloat8_b
    mc = {"l1_i": ttnn.L1_MEMORY_CONFIG,
          "l1_ws": ttnn.MemoryConfig(TM.WIDTH_SHARDED, BT.L1, ttnn.ShardSpec(crs(0, 0, 7, 3), (K, N // 32), RM))
          }.get(c["w"], ttnn.DRAM_MEMORY_CONFIG)
    t = ttnn.from_torch(w_t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    return t, ttnn.to_torch(t).float().reshape(K, N), ttnn.MathFidelity.HiFi4


def info_of(w, fid_name, dst32):
    """the C++ op's last_info for the layout the call ran: a raw weight's cached wrapper, its bf16-Dst copy"""
    if not isinstance(w, amm.AutoMatmulWeight):
        w = amm._raw_weight(w, fid_name, False)
    if not dst32:
        w = next((c for k, c in w.__dict__.get("_dst_copies", {}).items() if not k[0]), w)  # (dst_fp32, act_exact) copies
    return dict(w.last_info or {})


def check_accuracy(name, got, ref, dst32):
    got = got.float().reshape(ref.shape)
    p = pcc(got, ref)
    e = float((got - ref).abs().max())
    lim = MAXABS_FRAC[dst32] * float(ref.abs().max())
    assert p >= PCC_MIN[dst32], f"{name}: PCC {p:.6f} < {PCC_MIN[dst32]}"
    assert e <= lim, f"{name}: max abs error {e:.5f} > {lim:.5f}"
    return p, e


def run_case(device, name):
    c = CASES[name]
    M, K, N = c["M"], c["K"], c["N"]
    w, w_ref, fid = make_weight(device, c)
    fid_name = "HiFi4"
    torch.manual_seed(1)
    B = c.get("B", 1)
    tra = c.get("tra", False)
    a_shape = (1, B, K, M) if tra else (1, B, M, K)
    a_t = torch.randn(*a_shape) * 0.5
    amc = ttnn.DRAM_MEMORY_CONFIG
    if c.get("in") == "l1_ws":
        amc = ttnn.MemoryConfig(TM.WIDTH_SHARDED, BT.L1, ttnn.ShardSpec(crs(0, 0, 7, 0), (M, K // 8), RM))
    a = ttnn.from_torch(a_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=amc)
    a_q = ttnn.to_torch(a).float()
    if tra:
        a_q = a_q.transpose(-1, -2)
    kw = dict(compute_kernel_config=ckc_of(device, fid, c["dst32"]), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if c["plan"] is not None:
        kw["plan"] = c["plan"]
    if tra:
        kw["transpose_a"] = True
    ref = a_q @ w_ref
    if c.get("bias"):
        torch.manual_seed(2)
        b = ttnn.from_torch(torch.randn(N), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        kw["bias"] = b
        ref = ref + ttnn.to_torch(b).float().reshape(1, 1, 1, N)
    mgr = None
    if c.get("sub"):
        mgr = device.create_sub_device_manager([ttnn.SubDevice([crs(*c["sub"])])], 0)
        device.load_sub_device_manager(mgr)
        kw["sub_device_id"] = ttnn.SubDeviceId(0)
    try:
        y = amm.linear(a, w, **kw)
        got = ttnn.to_torch(y)
        info = info_of(w, fid_name, c["dst32"])
    finally:
        if mgr is not None:
            device.clear_loaded_sub_device_manager()
            device.remove_sub_device_manager(mgr)
    assert list(y.shape) == [1, B, M, N], (list(y.shape), name)
    assert info.get("io", []) == [], f"{name}: converted ({info.get('io')}), expected native"
    if c["mode"] is not None:
        assert info.get("mode") == c["mode"], f"{name}: ran {info.get('mode')}, expected {c['mode']} ({info})"
    p, e = check_accuracy(name, got, ref, c["dst32"])
    return got, info


@pytest.mark.parametrize("name", [n for n in CASES if not n.startswith("batched")])
def test_int_combo(device, name):
    run_case(device, name)


def test_int_combo_batched_dst16(device):
    """4: the batched mode keeps its fp32 Dst under a bf16-Dst request: the same output as the default call, bit for
    bit, at the fp32-Dst accuracy, and the layout the call ran is the batched one."""
    got16, info16 = run_case(device, "batched_d16")
    c = CASES["batched_d16"]
    w, w_ref, fid = make_weight(device, c)
    torch.manual_seed(1)
    a = ttnn.from_torch(torch.randn(1, c["B"], c["M"], c["K"]) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                        device=device)
    got32 = ttnn.to_torch(amm.linear(a, w, compute_kernel_config=ckc_of(device, fid, True)))
    assert torch.equal(got16, got32), "a bf16-Dst request changed the batched mode's output (it must keep its fp32 Dst)"
    raw = amm._raw_weight(w, "HiFi4", False)
    assert raw.layout.batch == c["B"], raw.layout.batch
    check_accuracy("batched_d16 (fp32 Dst bounds)", got16, ttnn.to_torch(a).float() @ w_ref, True)
