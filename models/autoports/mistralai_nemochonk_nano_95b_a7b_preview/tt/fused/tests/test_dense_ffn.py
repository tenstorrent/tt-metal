"""Dense-FFN sublayer, one fused program per chip: hub read+norm -> w1 -> clamped sq ReLU -> w2 -> line all-gather
-> hub write. Two programs (parities 0 and 1) applied in turn to the persistent fp32 residual streams; compared with
torch after each, then timed in a trace.

    python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_dense_ffn B per_bank H [ckpt_block]
"""
import sys
import time
import traceback

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.ccl import ccl_cores
import torch
import ttnn

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.dense_ffn import DenseFFN, default_cores, FF
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.hub import D, HubPlan, ResidualState
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import GAIN_TOL, gain, round_srcb
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import (
    bfp8_roundtrip, gap_report, pcc, span_cycles, summarize_trace)

MAX_FORGET = 0.1


def csr(x):
    return torch.relu(16 * torch.tanh(x / 16)) ** 2


def rmsnorm(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def sublayer(X, W, bf16_act):
    a = torch.einsum("s,tsd->td", torch.sigmoid(W["read"]), X)
    g = rmsnorm(a, W["gamma"])
    if bf16_act:  # the device's activations: rounded by their producers to what LoFi multiplies (sfpu_round.h)
        g = round_srcb(g)
    h = csr(g @ W["w1"].T)
    if bf16_act:
        h = round_srcb(h)
    u = h @ W["w2"].T
    wr = 2.0 * torch.sigmoid(W["write"])
    ret = 1.0 - MAX_FORGET * torch.sigmoid(-W["ret"])
    return X * ret.view(1, 3, 1) + u.unsqueeze(1) * wr.view(1, 3, 1)


def fp8_like(w):
    """Random weights at deployed-like values: e4m3 per element, power-of-two scale per 1x32 block."""
    o, i = w.shape
    g = w.reshape(o, i // 32, 32)
    s = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448.0)))
    return ((g / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).reshape(o, i)


def weights(block):
    if block is None:
        torch.manual_seed(0)
        return dict(
            w1=fp8_like(torch.randn(FF, D) * D ** -0.5 * 2),
            w2=fp8_like(torch.randn(D, FF) * FF ** -0.5 * 0.2),
            gamma=1 + 0.3 * torch.randn(D),
            read=torch.randn(3), write=torch.randn(3), ret=torch.randn(3),
        )
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt

    P = f"layers.{block}."
    return dict(
        w1=ckpt.linear(P + "ffn.ffn.w1"), w2=ckpt.linear(P + "ffn.ffn.w2"),
        gamma=ckpt.vec(P + "ffn_norm.weight"),
        read=ckpt.vec(P + "ffn_connection.reader.read_logit"),
        write=ckpt.vec(P + "ffn_connection.writer.write_logit"),
        ret=ckpt.vec(P + "ffn_connection.writer.discount.retention_logit"),
    )


def tuning():
    import os

    t = {}
    for env, key, cast in (("NCF_BLOCK", "block_tiles", int), ("NCF_RING", "ring_blocks", int),
                           ("NCF_INFLIGHT", "max_inflight", int), ("NCF_NOC1", "noc1_share", float)):
        if env in os.environ:
            t[key] = cast(os.environ[env])
    return t


def time_pair(mesh, progs, reps=10, iters=10):
    ds = [p.descriptor() for p in progs]
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(reps):
            for p, d in zip(progs, ds):
                p.run(descriptor=d)
    finally:
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    t = time.perf_counter()
    for _ in range(iters):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh)
    dt = (time.perf_counter() - t) / (reps * iters * len(progs))
    ttnn.release_trace(mesh, tid)
    return dt * 1e6


def run_config(mesh, B, W, Wq, X0, per_bank, H, tune, check=True, trace_summary=True):
    placement, hub_cores, ccl, relay = default_cores(mesh, per_bank, H)
    print("RES cores streamers", [(b, c.x, c.y) for b, c in placement], "hub", [(c.x, c.y) for c in hub_cores],
          "ccl", [(c.x, c.y) for c in ccl_cores(ccl)], "relay", (relay.x, relay.y), flush=True)
    plan = HubPlan(mesh, B, hub_cores)
    state = ResidualState(plan)
    kw = dict(gamma=W["gamma"], read_logits=W["read"].tolist(), write_logits=W["write"].tolist(),
              retention_logits=W["ret"].tolist(), placement=placement, ccl_core=ccl, relay_core=relay, **tune)
    import os

    pf = int(os.environ.get("NCF_PREFETCH", "0"))  # cross-program prefetch: blocks per core
    rings = None
    if pf:
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.resident import Rings

        nbytes = tune.get("block_tiles", 8) * tune.get("ring_blocks", 24) * 1088
        rings = Rings(mesh, [c for _, c in placement], nbytes)
    f0 = DenseFFN(mesh, state, W["w1"], W["w2"], parity=0, ring_tensor=rings[0] if rings else None, **kw)
    f1 = DenseFFN(mesh, state, W["w1"], W["w2"], parity=1, weight_tensor=f0.weights,
                  ring_tensor=rings[1] if rings else None, **kw)
    if pf:
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.streamer import prime_program

        f0.streamers.prefetch_into(f1.streamers, pf)
        f1.streamers.prefetch_into(f0.streamers, pf)
        prime = prime_program(f0.streamers, rings[1], f0.streamers.pre)
        print(f"RES prefetch {f0.streamers.pre} blocks/core ({f0.streamers.pre * 8 * 1088 * len(placement) / 1e6:.2f}"
              f" MB/chip)", flush=True)
    wb = f0.floor_bytes
    tag = f"B={B} per_bank={per_bank} H={H} {tune}"
    print(f"RES {tag} weight MB/chip {wb / 1e6:.2f} floor_us@512 {wb / 512e3:.2f}", flush=True)
    state.write_x(X0)
    Xin = state.read_x(0)
    print(f"RES x roundtrip max err {float((Xin - X0).abs().max()):.3g}", flush=True)
    if pf:
        prime.run()
    for step, f in enumerate((f0, f1)):
        f.run()
        ttnn.synchronize_device(mesh)
        if not check:
            continue
        gq = sublayer(Xin, Wq, True)  # device model: bfp8 weights, bf16 activations, fp32 elsewhere
        gf = sublayer(Xin, W, False)  # fp32
        for chip in range(mesh.shape[1]):
            Y = state.read_x(chip)
            ud, uq, uf = Y - Xin, gq - Xin, gf - Xin
            g_q, g_f = gain(ud, uq), gain(ud, uf)
            ok = abs(g_q - 1) <= GAIN_TOL and abs(g_f - 1) <= GAIN_TOL
            print(f"RES step{step} chip{chip} update pcc(dev model)={pcc(ud, uq):.6f} pcc(fp32)={pcc(ud, uf):.6f}"
                  f" max|err| {float((ud - uq).abs().max()):.3g} / max|u| {float(uq.abs().max()):.3g}"
                  f" gain(dev model) {g_q:.5f} gain(fp32) {g_f:.5f} {'PASS' if ok else 'FAIL'}"
                  f" | x pcc(fp32) {pcc(Y, gf):.7f}", flush=True)
        Xin = state.read_x(0)
    if trace_summary:
        summarize_trace(f1.prog, None)
    us = time_pair(mesh, [f0.prog, f1.prog])
    print(f"RES gap (span0, gap, span1) us per chip {gap_report(f0.prog, f1.prog)}; footprint {f1.prog.footprint()}",
          flush=True)
    sp = span_cycles(f1.prog)
    print(f"RES steady-state kernel span (last replay, parity 1) cycles {sp} = us@1.35GHz "
          f"{[round(v / 1350, 1) for v in sp]}", flush=True)
    print(f"RES TIME {tag} us/program={us:.2f} GB/s={wb / us / 1e3:.1f} floor_ratio={us / (wb / 512e3):.3f}",
          flush=True)
    ttnn.deallocate(f0.weights[0])


def main():
    """argv: B per_bank H [ckpt_block]; NCF_SWEEP="pb:H:ring:inflight:block:noc1,..." runs several configs."""
    import os

    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    per_bank = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    H = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    block = int(sys.argv[4]) if len(sys.argv) > 4 else None
    W = weights(block)
    Wq = dict(W, w1=bfp8_roundtrip(W["w1"]), w2=bfp8_roundtrip(W["w2"]))
    for k in ("w1", "w2"):
        e = (Wq[k] - W[k]).norm() / W[k].norm()
        print(f"RES {k} bfp8 vs deployed: rel fro err {float(e):.3g} exact share "
              f"{float((Wq[k] == W[k]).float().mean()):.4f}", flush=True)
    torch.manual_seed(1)
    X0 = torch.randn(B, 3, D)
    configs = [(per_bank, H, tuning())]
    if os.environ.get("NCF_SWEEP"):
        configs = []
        for item in os.environ["NCF_SWEEP"].split(","):
            pb, h, ring, infl, blk, noc1 = item.split(":")
            configs.append((int(pb), int(h), dict(ring_blocks=int(ring), max_inflight=int(infl),
                                                  block_tiles=int(blk), noc1_share=float(noc1))))
    mesh = fmesh.open_mesh()
    try:
        for i, (pb, h, tune) in enumerate(configs):
            try:
                run_config(mesh, B, W, Wq, X0, pb, h, tune, check=True, trace_summary=(i == 0))
            except Exception:
                traceback.print_exc()
                print(f"RES ERROR config {pb} {h} {tune}", flush=True)
    finally:
        fmesh.close_mesh(mesh)


if __name__ == "__main__":
    from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused.tests.test_streamer import exit_on_fail

    exit_on_fail(main)
