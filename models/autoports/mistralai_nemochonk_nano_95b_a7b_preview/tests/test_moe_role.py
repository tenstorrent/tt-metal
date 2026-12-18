"""Device test of the MoE decode roles (tt/moe/role.py) in a FusedProgram, without the framework's streamers: the
J_gate logits and J_down latent are written into the landings from the host (semaphore counts 0), the J_up input
(rn slice) lands in a sink tensor on the red core. Real u from the fp32 reference (tests/moe_capture_u.py).

Checks per batch size: route id sets and weights (read back from the routes landing) vs a host routing of the same
logits; rn (all chips' slices) vs an fp64 golden on the device-held inputs and the device routing (rel, gain), and
vs the fp32 reference latent path. Timing: program wall time (synced) and the device span from the trace.

LANE=card: TP=2 (hidden slices of chips 0,1; golden restricted to them).
python tests/test_moe_role.py [--B 1,16] [--block 3] [--iters 20]
"""
import argparse
import os
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.common import close_mesh, heartbeat, open_mesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import to_rtiles
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import FusedProgram, crs
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import Dest, dram_bank_cores, noc_xy
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import layout as L
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.moe import role as MR

CAP = "/home/ttuser/bringup-nemochonk-claude/cache/moe_capture/u_capture.pt"


def relu2c(x):
    return torch.relu(16 * torch.tanh(x / 16)) ** 2


def round_srcb(x):
    b = x.float().contiguous().view(torch.int32)
    return ((b + 0x10000) & ~0x1FFFF).view(torch.float32)


def stats(t, g):
    t, g = t.double().flatten(), g.double().flatten()
    rel = ((t - g).norm() / g.norm()).item()
    gain = float((t * g).sum() / (g * g).sum())
    return f"rel {rel:.3e} gain {gain:.5f}"


def route_host(logits, bias, active):
    p = torch.sigmoid(logits)
    ids = torch.topk(p + bias, 10, dim=-1).indices
    w = p.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * 3.16
    w[~active] = 0
    return ids, w


def from_rtiles(flat, B, K, R, RT, dtype):
    """inverse of to_rtiles for bytes -> [B, K] float"""
    v = flat.view(dtype)[: RT * R * K].float()
    rows = []
    for rt in range(RT):
        blk = v[rt * R * K:(rt + 1) * R * K].reshape(K // 32, 2, R, 16).permute(2, 0, 1, 3).reshape(R, K)
        rows.append(blk)
    return torch.cat(rows)[:B]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", default="1,16")
    ap.add_argument("--block", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--inactive", type=int, default=5, help="token made inactive (pos -1) when B > it; -1 = none")
    ap.add_argument("--hifi", type=int, default=0, help="expert matmuls at HiFi2 (phase-major)")
    ap.add_argument("--pb", type=int, default=2, help="expert workers per DRAM bank (2 or 4)")
    ap.add_argument("--nc", type=int, default=24, help="combine cores (a divisor of 24)")
    a = ap.parse_args()
    blk = ckpt.blocks()[a.block]
    pre = ckpt.sub(blk, "ffn")
    cap = torch.load(CAP)["data"]
    u_all = cap[f"b{a.block:02d}.shortcut_normed_in"]
    with heartbeat("golden weights", every=30):
        gate = ckpt.linear(pre + "gate")
        down = ckpt.linear(pre + "routed_expert_down_proj")
        bias = ckpt.vec(pre + "router_biases").float()
        gamma = ckpt.vec(pre + "routed_expert_norm.weight").float()
    mesh = open_mesh()
    try:
        TP = int(mesh.shape[1])
        H = L.HID_CHIP * TP  # hidden units on these chips
        ex_cache = {}

        def expert(e):
            if e not in ex_cache:
                w1 = ckpt.mxfp4(f"{pre}experts.{e}.w1")[:H].double()
                w2 = ckpt.mxfp4(f"{pre}experts.{e}.w2")[:, :H].double()
                ex_cache[e] = (w1, w2)
            return ex_cache[e]

        w = MR.MoEDecodeWeights(mesh, blk)
        grid = mesh.compute_with_storage_grid_size()
        placement = dram_bank_cores(mesh, a.pb)
        taken = {(c.x, c.y) for _, c in placement}
        free = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in taken]
        print(f"TP={TP} grid {grid.x}x{grid.y}; expert cores {[(b, c.x, c.y) for b, c in placement]}", flush=True)
        for B in [int(v) for v in a.B.split(",")]:
            # router rectangle: widest free run of rows
            rcores = None
            for wdt in (4, 2, 1):
                h = (B + wdt - 1) // wdt
                if wdt * h != B:
                    continue
                for y0 in range(grid.y - h + 1):
                    for x0 in range(grid.x - wdt + 1):
                        run = [(x, y) for y in range(y0, y0 + h) for x in range(x0, x0 + wdt)]
                        if all(p not in taken for p in run):
                            rcores = [ttnn.CoreCoord(x, y) for x, y in run]
                            break
                    if rcores:
                        break
                if rcores:
                    break
            used = taken | {(c.x, c.y) for c in rcores}
            rest = [c for c in free if (c.x, c.y) not in used]
            ccores, red = rest[:a.nc], rest[a.nc]
            res = MR.MoEResident(mesh, B, red, mode="resident")  # host-written logits and x landings
            R, RT, S, EPC = res.R, res.RT, res.S, res.EPC
            u = u_all[:B].float()
            active = torch.ones(B, dtype=torch.bool)
            pos_t, pos_addr = None, 0
            if 0 <= a.inactive < B:
                active[a.inactive] = False
                pos = torch.arange(B, dtype=torch.int32).reshape(1, B)
                pos[0, a.inactive] = -1
                pos_t = ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                pos_addr = pos_t.buffer_address()
            logits = u @ gate.T  # fp32 (the framework's HiFi J_gate)
            x_dev = round_srcb(u @ down.T)  # J_down output rounded for LoFi (exact in bf16)
            # landings
            lg, xs = [], []
            for c in range(TP):
                lg.append(to_rtiles(logits[:, c * EPC:(c + 1) * EPC], R, RT).float().contiguous().view(torch.uint8))
                xs.append(to_rtiles(x_dev.bfloat16(), R, RT).contiguous().view(torch.uint8))
            res.write("logits", lg)
            res.write("x", xs)
            # program
            prog = FusedProgram(mesh, f"moe_role_test_b{B}")
            sink_rows = (RT * S * res.tb16 + 127) // 128
            shard = ttnn.ShardSpec(crs([red]), [sink_rows, 32], ttnn.ShardOrientation.ROW_MAJOR)
            sink = ttnn.allocate_tensor_on_device(
                ttnn.Shape([sink_rows, 32]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh,
                ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard))
            prog.io_tensors.append(sink)
            s_sink = prog.sem("sink", [red])
            sx, sy = noc_xy(mesh, red)
            dest = Dest(0, sx, sy, sx, sy, sink.buffer_address(), s_sink, 1, 0, 0, 0, S * res.tb16)
            moe = MR.MoEDecode(prog, res, w, router_cores=rcores, expert_cores=placement, combine_cores=ccores,
                               logits_count=lambda chip, core: 0, x_count=lambda chip, core: 0,
                               up_act_dest=lambda chip: dest, pos_addr=pos_addr, hifi=bool(a.hifi))
            prog.enable_trace()
            desc = prog.descriptor()
            t0 = time.perf_counter()
            prog.run(descriptor=desc)
            ttnn.synchronize_device(mesh)
            print(f"RES B={B} first run {1e3 * (time.perf_counter() - t0):.1f} ms (incl. compile)", flush=True)
            # ---- check routes
            rec = res.read("routes", moe.expert_cores[0])[0].view(torch.int32)[: B * 32].reshape(B, 32)
            ids_d = rec[:, :10].long()
            n_d = rec[:, 15]
            wts_d = rec[:, 16:26].contiguous().view(torch.float32)
            ids_h, wts_h = route_host(logits, bias, active)
            same = sum(set(ids_d[t].tolist()) == set(ids_h[t].tolist()) for t in range(B) if active[t])
            nact = int(active.sum())
            ok_n = all((int(n_d[t]) == 10) == bool(active[t]) for t in range(B))
            # weights in id order where the sets agree
            wr = []
            for t in range(B):
                if active[t] and set(ids_d[t].tolist()) == set(ids_h[t].tolist()):
                    o1, o2 = torch.argsort(ids_d[t]), torch.argsort(ids_h[t])
                    wr.append(((wts_d[t][o1] - wts_h[t][o2]).abs().max() / wts_h[t].abs().max()).item())
            print(f"RES B={B} routes: id sets equal {same}/{nact} active, n flags ok {ok_n}, "
                  f"weights max rel {max(wr) if wr else float('nan'):.2e}", flush=True)
            # ---- golden rn on device-held inputs and device routing
            acc = torch.zeros(B, L.LATENT, dtype=torch.float64)
            for t in range(B):
                if not active[t]:
                    continue
                for s in range(10):
                    e = int(ids_d[t, s])
                    w1, w2 = expert(e)
                    a1 = relu2c(x_dev[t].double() @ w1.T) * float(wts_d[t, s])
                    acc[t] += a1 @ w2.T
            rn_g = acc * torch.rsqrt(acc.pow(2).mean(-1, keepdim=True) + ckpt.EPS) * gamma.double()
            # fp32 path (fp32 x, host routing)
            acc32 = torch.zeros(B, L.LATENT, dtype=torch.float64)
            x32 = (u @ down.T).double()
            for t in range(B):
                if not active[t]:
                    continue
                for s in range(10):
                    w1, w2 = expert(int(ids_h[t, s]))
                    acc32[t] += (relu2c(x32[t] @ w1.T) * float(wts_h[t, s])) @ w2.T
            rn32 = acc32 * torch.rsqrt(acc32.pow(2).mean(-1, keepdim=True) + ckpt.EPS) * gamma.double()
            outs = []
            for c, t in enumerate(ttnn.get_device_tensors(sink)):
                b = ttnn.to_torch(t).to(torch.int32).contiguous().view(torch.uint8).reshape(-1)
                outs.append(from_rtiles(b, B, S * 32, R, RT, torch.bfloat16))
            rn_d = torch.cat(outs, dim=1)  # [B, 768]
            act = active.nonzero().flatten()
            print(f"RES B={B} rn vs fp64 golden (device inputs, device routing): {stats(rn_d[act], rn_g[act])}; "
                  f"vs fp32 path: {stats(rn_d[act], rn32[act])}; inactive rows max |rn| "
                  f"{rn_d[~active].abs().max().item() if (~active).any() else 0.0:.3e}", flush=True)
            # pre-norm latent: the red core's acc landing (TP source partials of this chip's slice)
            accs = []
            for c, b in enumerate(res.read("acc", red)):
                if res.ag:  # all-gather tail: TP whole 24-tile partials; this chip's slice of their sum
                    nb = 24 * res.tb32
                    full = sum(from_rtiles(b[q * nb:(q + 1) * nb].contiguous(), B, 24 * 32, R, RT, torch.float32)
                               for q in range(TP))
                    accs.append(full[:, c * S * 32:(c + 1) * S * 32])
                    continue
                nb = RT * S * res.tb32
                accs.append(sum(from_rtiles(b[q * nb:(q + 1) * nb].contiguous(), B, S * 32, R, RT, torch.float32)
                                for q in range(TP)))
            acc_d = torch.cat(accs, dim=1)
            print(f"RES B={B} routed latent acc (pre-norm) vs fp64 golden: {stats(acc_d[act], acc[act])}", flush=True)
            # ---- timing
            tr = prog.read_trace()
            for chip, cores in tr.items():
                evs = [(e, t) for c in cores.values() for r in c.values() for e, t in r]
                if evs:
                    t0d = min(t for _, t in evs)
                    t1d = max(t for _, t in evs)
                    print(f"RES B={B} chip {chip} trace span {(t1d - t0d) / 1350:.1f} us", flush=True)
                    if chip == 0:
                        def last(core, risc):
                            v = cores.get((core.x, core.y), {}).get(risc, [])
                            return [(hex(e), round((t - t0d) / 1350, 1)) if e < 0x10000000 else
                                    ("val", round((e & 0xFFFFFFF) * 16 / 1350, 1)) for e, t in v]
                        print("  router0 ncrisc", last(rcores[0], "ncrisc"), "trisc", last(rcores[0], "trisc0"),
                              flush=True)
                        print("  router0 brisc", last(rcores[0], "brisc"), flush=True)
                        print(f"  router{B - 1} brisc", last(rcores[-1], "brisc"), flush=True)
                        # experts: routes arrival, reads end, ring-room stall, compute weight wait, compute end
                        rows = []
                        for c in moe.expert_cores:
                            nc_ = cores.get((c.x, c.y), {})
                            ev = {e: (t - t0d) / 1350 for e, t in nc_.get("ncrisc", []) if e < 0x10000000}
                            st = [(e & 0xFFFFFFF) * 16 / 1350 for e, t in nc_.get("ncrisc", []) if e >= 0x10000000]
                            evt = {e: (t - t0d) / 1350 for e, t in nc_.get("trisc0", []) if e < 0x10000000}
                            ww = [(e & 0xFFFFFFF) * 16 / 1350 for e, t in nc_.get("trisc0", []) if e >= 0x10000000]
                            rows.append((ev.get(0x101, -1), ev.get(0x103, -1), st[0] if st else -1,
                                         ww[0] if ww else -1, evt.get(0x302, -1)))
                        import statistics as _st
                        cols = list(zip(*rows))
                        names = ["routes", "reads end", "ring stall", "w wait", "compute end"]
                        print("  experts (min/med/max us): " + "; ".join(
                            f"{nm} {min(v):.1f}/{_st.median(v):.1f}/{max(v):.1f}" for nm, v in zip(names, cols)),
                              flush=True)
                        print("  expert0 ncrisc", last(moe.expert_cores[0], "ncrisc"), "brisc",
                              last(moe.expert_cores[0], "brisc"), "trisc", last(moe.expert_cores[0], "trisc0"),
                              flush=True)
                        print("  combine0 ncrisc", last(ccores[0], "ncrisc"), "trisc", last(ccores[0], "trisc0"), "brisc", last(ccores[0], "brisc"), flush=True)
                        print("  red ncrisc", last(red, "ncrisc"), flush=True)
                        print("  red brisc", last(red, "brisc"), "trisc", last(red, "trisc0"), flush=True)
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(a.iters):
                prog.run(descriptor=desc)
            ttnn.synchronize_device(mesh)
            dt = (time.perf_counter() - t0) / a.iters
            nu = len({int(e) for t in range(B) if active[t] for e in ids_d[t]})
            floor = nu * L.expert_stride("bfp8") * L.BANKS / 512e9
            print(f"RES B={B} program {dt * 1e6:.1f} us/run (host-synced loop, incl. dispatch); |U| = {nu}; expert "
                  f"DRAM floor {floor * 1e6:.1f} us", flush=True)
            del prog, moe, res
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
