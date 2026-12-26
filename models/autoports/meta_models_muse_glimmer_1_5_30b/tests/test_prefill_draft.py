"""The prefill's option `draft`: K and V of the DFlash drafter's context (reference/drafter.py, Drafter.context) for every prompt token.
Usage: bits [TEXT] | time [TOKENS] | pool [TOKENS]
bits: the context program alone on the fp32 features, then behind the layers, against fp32; the target's K, V and hidden states with and
without the option; every bucket and two rows in a call give the same bits. time: traced, with and without. pool: free DRAM with
caches of TOKENS tokens for target and drafter."""
import os, sys, time
import numpy as np, torch, ttnn
from safetensors import safe_open
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reference"))
import drafter as R  # noqa: E402

H5, FEATS = 5 * L.H, f"{WORK}/ref/draft/fp32"
rel = lambda g, r: ((g - r).norm() / r.norm()).item()  # noqa: E731
gain = lambda g, r: ((g * r).sum() / (r * r).sum()).item() - 1  # noqa: E731


def reference():
    r = object.__new__(R.Drafter)  # the context's weights only
    f = safe_open(f"{R.path()}/model.safetensors", "pt")
    r.w = {n.removesuffix(".weight"): f.get_tensor(n).float() for n in f.keys() if n.startswith(("fc", "hidden_norm")) or ".self_attn." in n}
    return r


def caches(mesh, blocks):
    return [[KV.allocate(mesh, blocks) for _ in range(2)] for _ in range(5)]


def read_draft(cache, table, n):
    """[5 layers] of (k, v) [8 heads, n, 128]"""
    out, b = [], torch.as_tensor(np.asarray(table)[: -(-n // 128)].copy())
    for pair in cache:
        kv = [KV.read(t)[:, b] for t in pair]  # [4 chips, blocks, 32, 32, 32]
        x = [KV.unpack(kv[h % 2][h // 2]) for h in range(8)]
        out.append(tuple(torch.stack([y[i].reshape(-1, 128)[:n] for y in x]).double() for i in range(2)))
    return out


def compare(name, got, ref, lo=0):
    worst = 0
    for i, (g, r) in enumerate(zip(got, ref)):
        line = f"DRAFT {name} layer {i}:"
        for what, a, b in zip("KV", g, r):
            a, b = a[:, lo:], b[:, lo : lo + a.shape[1]].double()
            t = (a - b).norm(dim=-1) / b.norm(dim=-1)
            heads = [rel(x, y) for x, y in zip(a, b)]
            worst = max(worst, rel(a, b))
            line += f" {what} rel {rel(a, b):.2e} gain-1 {gain(a, b):+.1e} worst head {max(heads):.2e} token median {t.median():.2e} p99 {t.flatten().kthvalue(int(0.99 * t.numel()))[0]:.2e};"
        print(line, flush=True)
    return worst


def setup(mesh, blocks, max_pos, options):
    ck = L.Checkpoint()
    w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
    emb = D.embed_tensors(mesh, ck)
    dw = P.draft_weights(mesh, f"{WORK}/tt_cache/draft_ctx")
    out = []
    for on in options:
        last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        kv = [KV.allocate(mesh, blocks) for _ in range(L.LAYERS)]
        draft = dw | {"cache": caches(mesh, blocks)} if on else None
        out.append(P.Prefill(mesh, ck, w, kv, embed=emb, last=last, max_pos=max_pos, draft=draft))
    return out


def bits(text):
    ok, mesh = True, open_mesh()
    try:
        f = safe_open(f"{FEATS}/{text}.safetensors", "pt")
        ids, feats = f.get_tensor("ids").numpy(), f.get_tensor("feats").float()
        n, blocks = len(ids), 64
        ref = reference().context(feats)
        off, on = setup(mesh, blocks, 8192, (False, True))
        rng = np.random.default_rng(0)
        perm, other = rng.permutation(blocks), rng.permutation(blocks)
        print(f"DRAFT loaded, {text}: {n} tokens", flush=True)
        # the context program alone, on the reference's features
        cache = on.draft["cache"]
        for key, prog in on.progs.items():
            C = prog["plan"].tokens
            for a in range(0, n, C):
                x = torch.zeros(5, C, L.H)
                part = feats[a : a + C]
                x[:, : len(part)] = part.reshape(-1, 5, L.H).transpose(0, 1)
                y = torch.zeros(1, 1, on.taps.shape[2], L.H)
                y[0, 0, : 5 * C] = x.reshape(-1, L.H)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(y, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=on.rep), on.taps)
                on.write(prog, [(ids[a : a + C], a, perm)])
                ttnn.generic_op(*prog["ops"][1])
                ttnn.synchronize_device(mesh)
            got = read_draft(cache, perm, n)
            if key == (1, 1):
                first = got
                ok &= compare("context alone, fp32 features", got, ref) < 0.02
            else:
                same = all(torch.equal(x, y) for g, h in zip(got, first) for x, y in zip(g, h)); ok &= same
                print(f"DRAFT context alone, bucket {C}: same bits as 128 {same}", flush=True)
        # behind the layers, prompt in the largest chunks; the target must not notice
        hid = {}
        for name, pf in (("off", off), ("on", on)):
            for a in range(0, n, 512):
                pf.submit([(ids[a : a + 512], a, perm)], 0)
                hid[name, a] = ttnn.to_torch(ttnn.get_device_tensors(pf.last)[0])
        same = all(torch.equal(hid["off", a], hid["on", a]) for a in range(0, n, 512)); ok &= same
        print(f"DRAFT target hidden states with the option: same bits {same}", flush=True)
        used = torch.as_tensor(perm[: -(-n // 128)].copy())
        diff = [l for l in range(L.LAYERS) if not torch.equal(KV.read(off.kv[l])[:, used], KV.read(on.kv[l])[:, used])]; ok &= not diff
        print(f"DRAFT target K and V with the option: layers that differ {diff}", flush=True)
        got = read_draft(cache, perm, n)
        compare("behind the layers", got, ref)
        t = torch.stack([ttnn.to_torch(x)[0, 0] for x in ttnn.get_device_tensors(on.taps)])  # the last chunk's
        same = all(torch.equal(t[0], x) for x in t); ok &= same
        a = (n - 1) // 512 * 512
        for k in range(5):  # chunk's bucket: rows of the smallest that holds the rest
            C = next(p["plan"].tokens for p in on.progs.values() if p["plan"].tokens >= n - a)
            x, r = t[0, k * C : k * C + n - a].double(), feats[a:, k * L.H : (k + 1) * L.H].double()
            print(f"DRAFT tap {P.TAP_LAYERS[k]}: positions {a}..{n - 1}: rel {rel(x, r):.2e} gain-1 {gain(x, r):+.1e}; chips equal {same}", flush=True)
        # 128-token chunks into other blocks, and two rows in one call
        for a in range(0, n, 128):
            on.submit([(ids[a : a + 128], a, other)])
        g = read_draft(cache, other, n)
        same = all(torch.equal(x, y) for p, q in zip(got, g) for x, y in zip(p, q)); ok &= same
        print(f"DRAFT chunks of 128 in other blocks: same bits as 512 {same}", flush=True)
        table, short = rng.permutation(blocks), ids[1000:1100]
        on.submit([(short, 0, table)]); alone = read_draft(cache, table, 100)
        table2 = np.roll(table, 7)
        for a in range(0, 1024, 512):
            on.submit([(ids[a : a + 512], a, perm)])
        on.submit([(short, 0, table2), (ids[1024:1300], 1024, perm)], 1)
        g, h = read_draft(cache, table2, 100), read_draft(cache, perm, 1300)
        same = all(torch.equal(x, y) for p, q in zip(alone, g) for x, y in zip(p, q)); ok &= same
        same2 = all(torch.equal(x[:, 1024:], y[:, 1024:1300]) for p, q in zip(h, got) for x, y in zip(p, q)); ok &= same2
        print(f"DRAFT two rows in a call: same bits as alone {same}, {same2}", flush=True)
    finally:
        close_mesh(mesh)
    return ok


def timing(n):
    mesh = open_mesh()
    try:
        pfs = dict(zip(("off", "on"), setup(mesh, -(-n // 1024) * 8 + 8, 1 << 20, (False, True))))
        for pf in pfs.values():
            pf.warmup(False)
        for pf in pfs.values():
            pf.warmup(True)
        ids, table = np.arange(n) % 5000 + 100, np.arange(n // 128)
        for m in (128, 256, 512, 4096, n):
            med = {}
            for rep in range(3 if m > 4096 else 15):  # taken in turn
                for name, pf in pfs.items():
                    ttnn.synchronize_device(mesh); t0 = time.time()
                    for a in range(0, m, 512):
                        pf.submit([(ids[a : min(m, a + 512)], a, table)], 0 if a + 512 >= m else None)
                    ttnn.synchronize_device(mesh); med.setdefault(name, []).append((time.time() - t0) * 1e3)
            q = {k: sorted(v)[len(v) // 2] for k, v in med.items()}
            print(f"DRAFT time {m} tokens: off {q['off']:.2f} on {q['on']:.2f} ms (min {min(med['off']):.2f} / {min(med['on']):.2f}), added {q['on'] - q['off']:.2f} ms, {(q['on'] - q['off']) * 4096 / m:.2f} ms per 4096 tokens", flush=True)
        # the context program alone, stage by stage
        pf = pfs["on"]
        for b in pf.BUCKETS:
            op = pf.build_ctx(P.Plan(*b), pf.progs[b]["ctrl"], prof=True)
            pf.write(pf.progs[b], [(ids[: 128 * b[0] * b[1]], 0, table)])
            for _ in range(3):
                ttnn.generic_op(*op); ttnn.synchronize_device(mesh)
            print(f"DRAFT stages of the context program, {128 * b[0] * b[1]} tokens", flush=True)
            P.print_profile(pf)
    finally:
        close_mesh(mesh)
    return True


def pool(n):
    mesh = open_mesh()
    try:
        view = lambda: ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)  # noqa: E731
        def show(what):
            v = view()
            print(f"DRAFT pool, {what}: free per bank {v.total_bytes_free_per_bank / 1e6:.0f} MB of {v.total_bytes_per_bank / 1e6:.0f}, largest piece {v.largest_contiguous_bytes_free_per_bank / 1e6:.0f}; used per chip {(v.total_bytes_per_bank - v.total_bytes_free_per_bank) * v.num_banks / 1e9:.2f} GB", flush=True)
        show("empty")
        ck, blocks = L.Checkpoint(), n // 128
        rows = blocks // L.BANKS * L.BLOCK_TILES
        new = lambda: ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows * 32, 256]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, L.dram_mem(rows))  # noqa: E731
        kv = [new() for _ in range(L.LAYERS)]; show("target KV")
        cache = [[new(), new()] for _ in range(5)]; show("drafter KV")
        w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
        head = L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/head"); show("target weights, head")
        emb = D.embed_tensors(mesh, ck); show("embedding")
        dw = P.draft_weights(mesh, f"{WORK}/tt_cache/draft_ctx"); show("the context's weights")
        last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        pf = P.Prefill(mesh, ck, w, kv, embed=emb, last=last, max_pos=n, draft=dw | {"cache": cache}); show("the prefill's own tensors")
        ids = np.arange(512) % 5000 + 100
        pf.warmup(False); pf.warmup(True)
        pf.submit([(ids, n - 512, np.arange(blocks))], 0); ttnn.synchronize_device(mesh); show("after a chunk at the end of the pool")
        del head
    finally:
        close_mesh(mesh)
    return True


if __name__ == "__main__":
    mode, arg = sys.argv[1], sys.argv[2:]
    torch.set_grad_enabled(False)
    r = bits(*(arg or ["agent_requests"])) if mode == "bits" else (timing if mode == "time" else pool)(int(arg[0]) if arg else {"time": 32768, "pool": 1 << 20}[mode])
    print("DRAFT", mode, "PASS" if r else "FAIL")
    sys.exit(0 if r else 1)
