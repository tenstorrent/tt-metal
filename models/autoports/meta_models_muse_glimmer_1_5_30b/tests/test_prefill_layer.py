"""One fused prefill layer (or a run of layers) against the fp32 goldens. Usage: LAYERS (0,3 one by one; 0-3 as one program) TEXT TOKENS R [prof]"""
import importlib
import os, sys, time
import torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

P = importlib.import_module(os.environ.get("PF_MODULE", "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill"))

def plan_of(r):
    """R (tile rows per core) or RxN (N half-chunks in flight)"""
    return P.Plan(*map(int, str(r).split("x")))


WORK = os.path.expanduser("~/bringup-muse-opus56/work")


def rel(a, b):
    a, b = a.double(), b.double()
    return f"rel err {((a - b).norm() / b.norm()).item():.3e} gain-1 {((a * b).sum() / (b * b).sum()).item() - 1:+.1e}"


def golden(text, l, key):
    root = os.environ.get("PF_GOLD", f"{WORK}/ref/goldens/{text}")  # PF_GOLD: a directory with other layers' fp32 states
    return safe_open(f"{root}/layer_{l:02d}.safetensors", "pt").get_tensor(key)


def kv_tensor(mesh, blocks):
    rows = -(-blocks // 8) * 32
    return ttnn.from_torch(torch.zeros(1, 1, rows * 32, 256), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=L.dram_mem(rows), mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def kv_read(t, chip, table, n):
    """-> K, V [n, 128] of the first n tokens"""
    x = ttnn.to_torch(ttnn.get_device_tensors(t)[chip])[0, 0]
    k, v = [], []
    for b in range(-(-n // 128)):
        p = int(table[b])
        t32 = x[p // 8 * 1024 : (p // 8 + 1) * 1024, p % 8 * 32 : (p % 8 + 1) * 32].reshape(32, 32, 32)
        k.append(torch.cat([torch.cat([t32[d * 4 + j] for d in range(4)], 1) for j in range(4)]))
        v.append(torch.cat([torch.cat([t32[16 + j * 4 + d] for d in range(4)], 1) for j in range(4)]))
    return torch.cat(k)[:n], torch.cat(v)[:n]


def main():
    layers = [tuple(map(int, x.split("-"))) for x in sys.argv[1].split(",")]
    text, n, R = sys.argv[2], int(sys.argv[3]), sys.argv[4]
    prof = len(sys.argv) > 5
    ck = L.Checkpoint()
    mesh = open_mesh()
    try:
        for run in layers:
            l, run = run[-1], range(run[0], run[-1] + 1)
            w = {m: {k: L.upload(mesh, lambda: L.layer_tensors(ck, m)[k], "bfp8", f"{WORK}/tt_cache/l{m:02d}.{k}") for k in "AM"} for m in run}
            nb = -(-n // 128)
            kv = {m: kv_tensor(mesh, max(64, nb + 8)) for m in run}
            pf = P.Prefill(mesh, ck, w, kv)
            plan = plan_of(R)
            x = golden(text, run[0], "input")[:n]
            table = torch.randperm(max(64, nb + 8))[: nb + 1]
            C, out = plan_of(R).tokens, []
            mk = lambda: ttnn.from_torch(torch.zeros(1, 1, C, L.H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                                         memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=pf.rep)  # fmt: skip
            xi, xo = mk(), mk()
            prog = pf.build(plan, x_in=xi, x_out=xo, prof=prof, opt=os.environ.get("PF_OPT", "O2"))
            for a in range(0, n, C):
                c = x[a : a + C]
                h = ttnn.from_torch(torch.nn.functional.pad(c, (0, 0, 0, C - len(c)))[None, None], dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, mesh_mapper=pf.rep)  # fmt: skip
                ttnn.copy_host_to_device_tensor(h, xi)
                t0 = time.time()
                pf.run(prog, [(list(range(len(c))), a, table)])
                ttnn.synchronize_device(mesh)
                print(f"chunk {a}: {(time.time() - t0) * 1e3:.2f} ms", flush=True)
                out.append([ttnn.to_torch(t)[0, 0, : len(c)] for t in ttnn.get_device_tensors(xo)])
            same = all(torch.equal(o[0], o[i]) for o in out for i in range(4))
            y, g = torch.cat([o[0] for o in out]), golden(text, l, "output")[:n]
            print(f"LAYER {l} {text} n {n} R {R}: output {rel(y, g)}; update {rel(y - x, g - x)}; chips equal {same}", flush=True)
            e = (y - g).norm(dim=-1) / g.norm(dim=-1)
            print(f"  per token median {e.median():.2e} p99 {e.quantile(0.99):.2e} worst "
                  f"{[(int(i), round(v.item(), 4)) for v, i in zip(*e.topk(6))]}", flush=True)  # fmt: skip
            for chip in (0, 2):
                k, v = kv_read(kv[l], chip, table, n)
                print(f"  chip {chip}: K {rel(k, golden(text, l, 'k')[chip // 2, :n])}; V {rel(v, golden(text, l, 'v')[chip // 2, :n])}", flush=True)
            if prof:
                P.print_profile(pf)
            for t in (xi, xo, *kv.values(), *[t for m in run for t in w[m].values()]):
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
