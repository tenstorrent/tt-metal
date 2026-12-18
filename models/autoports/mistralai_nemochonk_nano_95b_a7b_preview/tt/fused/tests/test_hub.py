"""HUB alone: read + RMSNorm -> activation to a sink core; tail write with partials written by the host.

    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_hub B H
(any 1xN mesh; every chip runs the same program on the same data)
"""
import sys
import traceback

import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import (
    D, NCHIP, Hub, HubPlan, ResidualState, from_rtiles, to_rtiles)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.program import (
    KERNEL_DIR, FusedProgram, Role, Variant, tile_bytes)
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import Dest, noc_xy, round_srcb
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    l1_tensor, pcc, summarize_trace)


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    torch.manual_seed(0)
    X = torch.randn(B, 3, D)
    gamma = 1 + 0.3 * torch.randn(D)
    rl, wl, ql = torch.randn(3), torch.randn(3), torch.randn(3)
    mesh = fmesh.open_mesh()
    try:
        hub_cores = [ttnn.CoreCoord(4 + i % 3, i // 3) for i in range(H)]
        sink = ttnn.CoreCoord(8, 8)
        plan = HubPlan(mesh, B, hub_cores)
        p = plan
        state = ResidualState(plan)
        state.write_x(X)
        # partials: 4 chip slots, random, in the hub layout [h][c][rt][f]
        Z = torch.randn(NCHIP, B, D) * 0.5
        zl = [to_rtiles(Z[c], p.R, p.RT).reshape(p.RT, p.flat, 1024) for c in range(NCHIP)]
        shards = []
        for h in range(p.H):
            for c in range(NCHIP):
                shards.append(zl[c][:, h * p.F:(h + 1) * p.F].reshape(-1, 1024))
        host = ttnn.from_torch(torch.cat(shards), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, state.z[0])
        import os

        dbg = int(os.environ.get("NCF_HUB_DEBUG", "0"))
        prog = FusedProgram(mesh, "hub_test")
        hub = Hub(prog, state, gamma=gamma, read_logits=ql.tolist(), write_logits=wl.tolist(),
                  retention_logits=rl.tolist(), parity=0, head_write=False, tail_write=True, debug=dbg,
                  dump=bool(os.environ.get('NCF_HUB_DUMP')))
        hub.zcount = [0] * p.H
        tb = tile_bytes(ttnn.bfloat16, p.R)
        sink_t = l1_tensor(mesh, sink, (p.RT * 96 * p.R, 32), ttnn.bfloat16)
        prog.io_tensors.append(sink_t)
        s_sink = prog.sem("sink", [sink] + hub_cores)
        sx, sy = noc_xy(mesh, sink)
        hub.act_dests.append(lambda chip, h, core: [
            Dest(0, sx, sy, sx, sy, sink_t.buffer_address() + h * p.F * 2048, s_sink, 1, 0, 0, 0, 96 * tb)])
        hub.role()
        prog.add_role(Role("sink", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([sink])],
                           per_core={"brisc": lambda chip, c: [0], "ncrisc": lambda chip, c: [1, s_sink, p.H]}))
        prog.enable_trace()
        prog.run()
        ttnn.synchronize_device(mesh)
        a = torch.einsum("s,tsd->td", torch.sigmoid(ql), X)
        ss = a.pow(2).sum(-1, keepdim=True)
        g = round_srcb(a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * gamma)
        g = {0: g, 1: a, 2: torch.rsqrt(ss / D + 1e-5).expand(B, D), 3: gamma.expand(B, D), 4: ss.expand(B, D)}.get(dbg, torch.zeros(B, D))
        if dbg >= 5:
            hh = dbg - 5
            sl = to_rtiles(a, p.R, p.RT).reshape(p.RT, p.flat, 1024)[:, hh * p.F:(hh + 1) * p.F]
            print(f"RES expected part of hub {hh}: per row tile sum of squares {sl.pow(2).sum((1, 2)).tolist()}", flush=True)
        print(f"RES debug mode {dbg}", flush=True)
        out = ttnn.to_torch(ttnn.get_device_tensors(sink_t)[0]).float().reshape(-1)
        gd = from_rtiles(out, p.R, p.RT, D, B)
        print(f"RES B={B} H={H} norm pcc={pcc(gd, g):.6f} max|err|={float((gd - g).abs().max()):.4g} "
              f"max|g|={float(g.abs().max()):.3g} gain={float((gd * g).sum() / (g * g).sum()):.5f}", flush=True)
        for r in range(min(B, 2)):
            print(f"RES row{r} dev {gd[r, :6].tolist()} ref {g[r, :6].tolist()}", flush=True)
        if dbg >= 4:
            print(f"RES raw act first 64 {out[:64].tolist()}", flush=True)
        u = Z.sum(0)
        wr = 2.0 * torch.sigmoid(wl)
        ret = 1.0 - 0.1 * torch.sigmoid(-rl)
        Xw = X * ret.view(1, 3, 1) + u.unsqueeze(1) * wr.view(1, 3, 1)
        Xd = state.read_x(0)
        print(f"RES write pcc={pcc(Xd - X, Xw - X):.7f} max|err|={float((Xd - Xw).abs().max()):.4g}", flush=True)
        print(f"RES write row0 dev {Xd[0, 0, :4].tolist()} ref {Xw[0, 0, :4].tolist()}", flush=True)
        if hub.dumps:
            def faces(t):  # one 32x32 tile in face order -> [32, 32]
                f = t.reshape(2, 2, 16, 16)
                return torch.cat([torch.cat([f[0, 0], f[0, 1]], 1), torch.cat([f[1, 0], f[1, 1]], 1)], 0)

            asq = to_rtiles(a, p.R, p.RT).reshape(p.RT, p.flat, 1024)
            for name, (t, pages) in hub.dumps.items():
                raw = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(p.H, pages, 1024)
                for h in range(min(p.H, 2)):
                    tl = faces(raw[h, 0])
                    print(f"RES dump {name} hub{h} tile0 rows0-1 cols0-5 {tl[:2, :6].tolist()} "
                          f"sum {float(tl.sum()):.5g} finite {bool(torch.isfinite(tl).all())}", flush=True)
            for h in range(min(p.H, 2)):
                sq0 = faces(asq[0, h * p.F] ** 2) if False else None
                exp_rows = (asq[0, h * p.F:(h + 1) * p.F] ** 2)
                fr = torch.stack([faces(t) for t in exp_rows])  # [F, 32, 32]
                print(f"RES expect sq hub{h} tile0 rows0-1 cols0-5 {fr[0, :2, :6].tolist()} "
                      f"part row sums (rows 0-3) {fr.sum(2).sum(0)[:4].tolist()}", flush=True)
        summarize_trace(prog, None)
    except Exception:
        traceback.print_exc()
        print("RES ERROR", flush=True)
    finally:
        fmesh.close_mesh(mesh)


def pre_main(B, H):
    """MoE-block hub: pre-read u = norm_sc(read_sc(X)), head write of the partials (z landing 0, parity 1), read
    g = norm(read(X')); u and g to two sink tensors."""
    torch.manual_seed(1)
    X = torch.randn(B, 3, D)
    gamma, gsc = 1 + 0.3 * torch.randn(D), 1 + 0.3 * torch.randn(D)
    rl, wl, ql, qs = torch.randn(3), torch.randn(3), torch.randn(3), torch.randn(3)
    mesh = fmesh.open_mesh()
    try:
        hub_cores = [ttnn.CoreCoord(4 + i % 3, i // 3) for i in range(H)]
        sink = ttnn.CoreCoord(8, 8)
        p = HubPlan(mesh, B, hub_cores)
        state = ResidualState(p)
        state.write_x(X)
        Z = torch.randn(NCHIP, B, D) * 0.5
        zl = [to_rtiles(Z[c], p.R, p.RT).reshape(p.RT, p.flat, 1024) for c in range(NCHIP)]
        shards = [zl[c][:, h * p.F:(h + 1) * p.F].reshape(-1, 1024) for h in range(p.H) for c in range(NCHIP)]
        host = ttnn.from_torch(torch.cat(shards), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        ttnn.copy_host_to_device_tensor(host, state.z[0])
        prog = FusedProgram(mesh, "hub_pre_test")
        hub = Hub(prog, state, gamma=gamma, read_logits=ql.tolist(), write_logits=wl.tolist(),
                  retention_logits=rl.tolist(), parity=1, head_write=True, tail_write=False,
                  pre_gamma=gsc, pre_read_logits=qs.tolist())
        hub.zcount = [0] * p.H
        tb = tile_bytes(ttnn.bfloat16, p.R)
        sinks = [l1_tensor(mesh, sink, (p.RT * 96 * p.R, 32), ttnn.bfloat16) for _ in range(2)]
        prog.io_tensors += sinks
        s_sink = prog.sem("sink", [sink] + hub_cores)
        sx, sy = noc_xy(mesh, sink)
        for lst, t in ((hub.pre_act_dests, sinks[0]), (hub.act_dests, sinks[1])):
            lst.append(lambda chip, h, core, t=t: [
                Dest(0, sx, sy, sx, sy, t.buffer_address() + h * p.F * 2048, s_sink, 1, 0, 0, 0, 96 * tb)])
        hub.role()
        prog.add_role(Role("sink", f"{KERNEL_DIR}/feeder_role.cpp", {}, [Variant([sink])],
                           per_core={"brisc": lambda chip, c: [0], "ncrisc": lambda chip, c: [1, s_sink, 2 * p.H]}))
        prog.enable_trace()
        prog.run()
        ttnn.synchronize_device(mesh)

        def norm(a, g):
            return round_srcb(a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-5) * g)

        u_ref = norm(torch.einsum("s,tsd->td", torch.sigmoid(qs), X), gsc)
        wr = 2.0 * torch.sigmoid(wl)
        ret = 1.0 - 0.1 * torch.sigmoid(-rl)
        Xw = X * ret.view(1, 3, 1) + Z.sum(0).unsqueeze(1) * wr.view(1, 3, 1)
        g_ref = norm(torch.einsum("s,tsd->td", torch.sigmoid(ql), Xw), gamma)
        ok = True
        for name, t, ref in (("u (pre-read)", sinks[0], u_ref), ("g (read after write)", sinks[1], g_ref)):
            out = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1)
            gd = from_rtiles(out, p.R, p.RT, D, B)
            gain = float((gd * ref).sum() / (ref * ref).sum())
            pc = pcc(gd, ref)
            ok &= pc > 0.9999 and abs(gain - 1) < 1e-3
            print(f"RES pre B={B} H={H} {name} pcc={pc:.6f} max|err|={float((gd - ref).abs().max()):.4g} "
                  f"gain={gain:.5f}", flush=True)
        Xd = state.read_x(0)
        print(f"RES pre write pcc={pcc(Xd - X, Xw - X):.7f} max|err|={float((Xd - Xw).abs().max()):.4g}", flush=True)
        print(f"RES hub_pre {'PASS' if ok else 'FAIL'}", flush=True)
        summarize_trace(prog, None)
    except Exception:
        traceback.print_exc()
        print("RES ERROR", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    if len(sys.argv) > 3 and sys.argv[3] == "pre":
        exit_on_fail(pre_main, int(sys.argv[1]), int(sys.argv[2]))
    else:
        exit_on_fail(main)
