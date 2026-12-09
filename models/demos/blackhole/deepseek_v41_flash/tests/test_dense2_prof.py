"""dense2 (opt2): zone profile of the bank_place decode ops as deployed (DSV41_DENSE_PLACE=1, DSV41_DENSE_RECT=1, router + shared expert
merged with DSV41_ROUTER_SHARED_SEQ=1), eager, under the device profiler (TT_METAL_DEVICE_PROFILER=1). One 1x8 mesh row (SkinnyShared needs
the 8 columns; the router needs the checkpoint gate of layer 2). Ops in launch order per T: af, sk (wo), rs (router + shared, T <= 16), rsb
(the same with DSV41_ROUTER_RBANK=1), D2P_REPS times after a warm-up whose zones are dropped. Env: D2P_T (4,8,16), D2P_OPS (af,sk,rs,rsb),
D2P_REPS (2)."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import attn_front, blaze_weight
from models.demos.blackhole.deepseek_v41_flash.tt.skinny import SkinnyWoAB
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

DIM, QL, HD, NQ = 5120, 1280, 512, 32768
for _k, _v in (
    ("DSV41_SKINNY_CT", "2"),
    ("DSV41_SKINNY_SBK1", "32"),
    ("DSV41_SKINNY_SBK2", "32"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
):
    os.environ.setdefault(_k, _v)


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384}], indirect=True)
@torch.no_grad()
def test_dense2_prof(mesh_device):
    md = mesh_device
    rep = ttnn.ReplicateTensorToMesh(md)
    torch.manual_seed(5)
    TS = [int(t) for t in os.environ.get("D2P_T", "4,8,16").split(",")]
    OPS = os.environ.get("D2P_OPS", "af,sk,rs,rsb").split(",")
    bf = lambda *s, sc=0.03: (torch.randn(*s) * sc).bfloat16().float()
    dev = lambda t, mc=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, memory_config=mc, mesh_mapper=rep
    )
    w1 = blaze_weight(md, bf(1, 1, DIM, QL + HD), ttnn.bfloat8_b, None, groups=[2, 2, 2, 1])
    w2 = blaze_weight(md, bf(1, 1, QL, NQ, sc=0.05), ttnn.bfloat8_b, 3, mesh_cols=8, groups=[2] * 8)
    gam = dev((1.0 + 0.2 * torch.randn(1, 1, 1, QL + HD)).expand(1, 1, 32, -1).contiguous(), ttnn.DRAM_MEMORY_CONFIG)
    skw = SkinnyWoAB(md, bf(4096, 8 * 1024), bf(8 * 1024, DIM))
    shw = SkinnyShared(md, bf(1, 1, DIM, 2304), bf(1, 1, DIM, 2304), bf(1, 1, 2304, DIM))
    for T in TS:
        gate = None
        if ("rs" in OPS or "rsb" in OPS) and T <= 16:
            from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate

            gate, _ = make_gate(md, 2, T)
        x = dev(torch.randn(1, 1, T, DIM).bfloat16().float())
        mk = lambda n: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        qr, kv, q = mk(QL), mk(HD), mk(NQ // 8)
        c = dev(torch.randn(1, 1, 32, 4608).bfloat16().float())
        part = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.L1_MEMORY_CONFIG
        )
        h = dev((torch.randn(1, 1, T, DIM) * 1.5).bfloat16().float(), ttnn.DRAM_MEMORY_CONFIG)

        def once():
            if "af" in OPS:
                attn_front(
                    x, w1, w2, gam, qr, kv, q, stage=3, eps=1e-6, ring_tiles=320, fp32=1, x_split=1, x_mcast=0, split=1
                )
                ttnn.synchronize_device(md)
            if "sk" in OPS:
                skw(c, T, part)
                ttnn.synchronize_device(md)
            for op, rb in (("rs", "0"), ("rsb", "1")):
                if op in OPS and T <= 16:
                    os.environ["DSV41_ROUTER_RBANK"] = rb
                    out = RS.run(gate, shw, h, T)
                    ttnn.synchronize_device(md)
                    os.environ["DSV41_ROUTER_RBANK"] = "0"
                    if out is not None:
                        p2, (wr, ir) = out
                        for t in (p2, wr, ir):
                            ttnn.deallocate(t)

        once()
        ttnn.ReadDeviceProfiler(md)
        for _ in range(int(os.environ.get("D2P_REPS", "2"))):
            once()
        ttnn.ReadDeviceProfiler(md)
        print(f"D2P_DONE T={T}", flush=True)
