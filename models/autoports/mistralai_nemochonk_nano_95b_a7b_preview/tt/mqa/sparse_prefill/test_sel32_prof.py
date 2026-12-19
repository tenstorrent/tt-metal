"""SEL32 cost per op (lead: bound a faster selection before building one). One stable-path pass at the served shapes:
R rows per chip x Lb keys (32M cap: R 256 at Lb 131072, R 512 at Lb 65536), rows at positions ~Lb - 8K.
Times every op of (A) the bf16 selection (indexer_score_dsa ... keep) and (B) SEL32 (scores32 + select), each
synchronized, median of 5 after a warm-up; then candidate restructurings with stock ops, each checked for bit-equality
with B's sc32 / keep:
  c1 matmul with fused relu (activation="relu"), c2 multiply with relu fused on input a, c3 addcmul (acc + s * w),
  c4 keep = ge(sc32, max(t32, -1e30)) without finite / logical_and (equal when t32 is finite; clamps -inf rows).
Prints a table per op and the projected B - A with the candidates.
Run (snapjob, a card lane): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_prof
"""
import hashlib
import statistics
import sys
import time
from collections import OrderedDict

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import prefill as P
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as SEL

TOPK = 2048


def dg(t):
    return tuple(hashlib.sha1(ttnn.to_torch(x).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
                 for x in ttnn.get_device_tensors(t))


class Clock:
    def __init__(self, mesh):
        self.mesh, self.t = mesh, OrderedDict()

    def __call__(self, name, fn, *a, **k):
        ttnn.synchronize_device(self.mesh)
        t0 = time.perf_counter()
        r = fn(*a, **k)
        ttnn.synchronize_device(self.mesh)
        self.t.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        return r


def run_bf16(c, qI, kI, wI, first_pos):
    R, L = int(qI.shape[2]), int(kI.shape[2])
    sc = c("A indexer_score_dsa", ttnn.experimental.indexer_score_dsa, qI, kI, wI, chunk_start_idx=first_pos,
           seq_shard_axes=[1], compute_kernel_config=P._idx_cfg())
    sc_t = c("A to_layout tile", ttnn.to_layout, sc, ttnn.TILE_LAYOUT)
    finite = c("A finite gt", ttnn.gt, sc_t, -1e30)
    sc_rm = c("A to_layout rm", ttnn.to_layout, sc_t, ttnn.ROW_MAJOR_LAYOUT)
    idx = c("A topk_large", ttnn.experimental.topk_large_indices, sc_rm, k=TOPK)
    last = c("A tau index", lambda: ttnn.typecast(ttnn.minimum(ttnn.typecast(ttnn.to_layout(
        ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK]), ttnn.TILE_LAYOUT), ttnn.float32), float(L - 1)),
        ttnn.uint32))
    tau = c("A gather", ttnn.gather, sc_t, -1, last)
    ge = c("A ge", ttnn.ge, sc_t, tau)
    keep = c("A logical_and", ttnn.logical_and, finite, ge)
    if sc_t.buffer_address() != sc.buffer_address():
        ttnn.deallocate(sc)
    for t in (sc_t, finite, sc_rm, idx, last, tau, ge, keep):
        ttnn.deallocate(t)


def run_sel32(c, qI, kI, wI32, first_pos, keep_out=False):
    mesh = qI.device()
    R, L = int(qI.shape[2]), int(kI.shape[2])
    acc = None
    for h in range(4):
        qh = c("B slice q", ttnn.slice, qI, [0, h, 0, 0], [1, h + 1, R, 128])
        s = c("B matmul fp32", ttnn.matmul, qh, kI, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=SEL._cfg())
        wh = c("B slice w", ttnn.slice, wI32, [0, 0, 0, h], [1, 1, R, h + 1])
        r = c("B relu", ttnn.relu, s)
        m = c("B multiply", ttnn.multiply, r, wh)
        for t in (qh, s, wh, r):
            ttnn.deallocate(t)
        if acc is None:
            acc = m
        else:
            a2 = c("B add", ttnn.add, acc, m)
            ttnn.deallocate(acc)
            ttnn.deallocate(m)
            acc = a2
    thr = ttnn.add(SEL._rowoff(mesh, R), float(first_pos))
    future = c("B future gt", ttnn.gt, SEL._colidx(mesh, L), thr)
    sc32 = c("B where", ttnn.where, future, float("-inf"), acc)
    for t in (acc, future, thr):
        ttnn.deallocate(t)
    finite = c("B finite gt", ttnn.gt, sc32, -1e30)
    sc_b = c("B typecast bf16", ttnn.typecast, sc32, ttnn.bfloat16)
    sc_rm = c("B to_layout rm", ttnn.to_layout, sc_b, ttnn.ROW_MAJOR_LAYOUT)
    idx = c("B topk_large", ttnn.experimental.topk_large_indices, sc_rm, k=TOPK)
    last = c("B tau index", lambda: ttnn.typecast(ttnn.minimum(ttnn.typecast(ttnn.to_layout(
        ttnn.slice(idx, [0, 0, 0, TOPK - 1], [1, 1, R, TOPK]), ttnn.TILE_LAYOUT), ttnn.float32), float(L - 1)),
        ttnn.uint32))
    tau_b = c("B gather", ttnn.gather, sc_b, -1, last)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh,
                                         ttnn.DRAM_MEMORY_CONFIG)
    out = c("B tau32 kernel", SEL.tau32, sc32, tau_b, out=out)
    t32 = c("B slice t32", ttnn.slice, out, [0, 0, 0, 0], [1, 1, R, 1])
    ge = c("B ge", ttnn.ge, sc32, t32)
    keep = c("B logical_and", ttnn.logical_and, finite, ge)
    for t in (finite, sc_b, sc_rm, idx, last, tau_b, out, ge):
        ttnn.deallocate(t)
    if keep_out:
        return sc32, t32, keep
    for t in (sc32, t32, keep):
        ttnn.deallocate(t)


def candidates(c, qI, kI, wI32, sc_ref, t32, keep_ref, first_pos, res):
    """Stock-op restructurings; each output compared with B's."""
    mesh = qI.device()
    R, L = int(qI.shape[2]), int(kI.shape[2])
    for name, mode in (("c1 matmul+relu, multiply, add", "mm_relu"), ("c2 matmul, multiply(relu a), add", "mul_relu"),
                       ("c3 matmul+relu, multiply / addcmul", "addcmul")):
        acc = None
        try:
            relu = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
            for h in range(4):
                qh = ttnn.slice(qI, [0, h, 0, 0], [1, h + 1, R, 128])
                wh = ttnn.slice(wI32, [0, 0, 0, h], [1, 1, R, h + 1])
                if mode == "mul_relu":
                    s = c(f"{name}: matmul", ttnn.matmul, qh, kI, transpose_b=True, dtype=ttnn.float32,
                          compute_kernel_config=SEL._cfg())
                    m = c(f"{name}: multiply", ttnn.multiply, s, wh, input_tensor_a_activations=relu)
                else:
                    s = c(f"{name}: matmul", ttnn.matmul, qh, kI, transpose_b=True, dtype=ttnn.float32,
                          compute_kernel_config=SEL._cfg(), activation="relu")
                    if mode == "addcmul" and acc is not None:
                        a2 = c(f"{name}: addcmul", ttnn.addcmul, acc, s, wh)
                        ttnn.deallocate(acc)
                        acc = a2
                        ttnn.deallocate(s)
                        ttnn.deallocate(qh)
                        ttnn.deallocate(wh)
                        continue
                    m = c(f"{name}: multiply", ttnn.multiply, s, wh)
                ttnn.deallocate(s)
                ttnn.deallocate(qh)
                ttnn.deallocate(wh)
                if acc is None:
                    acc = m
                else:
                    a2 = c(f"{name}: add", ttnn.add, acc, m)
                    ttnn.deallocate(acc)
                    ttnn.deallocate(m)
                    acc = a2
            thr = ttnn.add(SEL._rowoff(mesh, R), float(first_pos))
            future = ttnn.gt(SEL._colidx(mesh, L), thr)
            sc = ttnn.where(future, float("-inf"), acc)
            res.setdefault(name, dg(sc) == dg(sc_ref))
            for t in (acc, future, thr, sc):
                ttnn.deallocate(t)
        except Exception as e:  # noqa: BLE001 (report and go on)
            res[name] = f"error {type(e).__name__}: {str(e)[:160]}"
    try:
        t32c = ttnn.maximum(t32, -1e30)
        k4 = c("c4 ge(sc32, max(t32, -1e30))", ttnn.ge, sc_ref, t32c)
        res.setdefault("c4 keep without finite / and", dg(k4) == dg(keep_ref))
        ttnn.deallocate(k4)
        ttnn.deallocate(t32c)
    except Exception as e:  # noqa: BLE001
        res["c4"] = f"error {type(e).__name__}: {str(e)[:160]}"


def main():
    mesh = CM.open_mesh()
    nd = mesh.shape[1]
    try:
        g = torch.Generator().manual_seed(0)
        for R, L in ((256, 131072), (512, 65536)):
            first_pos = L - 8192 + 1024
            e4 = lambda t: t.to(torch.float8_e4m3fn).float()  # noqa: E731
            qI = ttnn.from_torch(e4(torch.randn(nd, 4, R, 128, generator=g) * 2), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            kI = ttnn.from_torch(e4(torch.randn(1, 1, L, 128, generator=g) * 2), dtype=ttnn.bfloat16,
                                 layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            w = torch.randn(nd, 1, R, 32, generator=g) * 0.05
            wI32 = ttnn.from_torch(w, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            wI = ttnn.from_torch(w[..., :4], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
            c = Clock(mesh)
            for it in range(6):
                if it == 1:
                    c.t.clear()  # first run compiles
                run_bf16(c, qI, kI, wI, first_pos)
                run_sel32(c, qI, kI, wI32, first_pos)
            sc32, t32, keep = run_sel32(Clock(mesh), qI, kI, wI32, first_pos, keep_out=True)
            res = {}
            for it in range(6):
                if it == 1:
                    for k in [k for k in c.t if k.startswith("c")]:
                        c.t.pop(k)
                candidates(c, qI, kI, wI32, sc32, t32, keep, first_pos, res)
            tot = {}
            print(f"== R {R} x Lb {L} (E = {R * L / 1e6:.1f} M per chip), ms per op (median of 5; sum over the 4 heads "
                  f"for per-head ops) ==", flush=True)
            for k, v in c.t.items():
                n = len(v) // 5 if len(v) >= 5 else 1  # calls per run
                per_run = statistics.median([sum(v[i * n:(i + 1) * n]) for i in range(len(v) // n)])
                tot.setdefault(k.split(" ")[0] if k[0] in "AB" else k.split(":")[0], 0.0)
                tot[k.split(" ")[0] if k[0] in "AB" else k.split(":")[0]] += per_run
                print(f"OP {k:44s} {per_run:8.3f} ms ({n} calls)", flush=True)
            for k, v in tot.items():
                print(f"TOTAL {k}: {v:.2f} ms", flush=True)
            print(f"RES R {R} Lb {L}: B - A = {tot.get('B', 0) - tot.get('A', 0):.2f} ms per pass; candidates "
                  f"bit-equal: {res}", flush=True)
            for t in (sc32, t32, keep, qI, kI, wI32, wI):
                ttnn.deallocate(t)
    finally:
        CM.close_mesh(mesh)


if __name__ == "__main__":
    main()
