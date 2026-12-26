"""A short suffix behind a long cached prefix gives the hidden state and the K, V (8 layers) of the full prefill, bit for bit. Usage: PREFIX[,PREFIX..]
Per prefix P: the full prompt of P + 700 tokens in chunks of 512; then, over the cached prefix, the suffix alone in other physical blocks, in
chunks of 512, 256 and 128, from P and from P - 384 (not a multiple of 512), with another request's chunk in between or in the same call.
Prints a checksum of the full prefill (hidden, K, V of the suffix), to compare builds."""
import hashlib, json, sys
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

prefixes, S = [int(x) for x in sys.argv[1].split(",")], 700
text = np.asarray(json.load(open(f"{WORK}/ref/long32k/texts.json"))[0]["ids"])
ck, ok, mesh = L.Checkpoint(), True, open_mesh()
try:
    N = max(prefixes) + 1024
    blocks = N // 1024 * 8 + 48
    w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
    kv = [KV.allocate(mesh, blocks) for _ in range(L.LAYERS)]
    last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    pf = P.Prefill(mesh, ck, w, kv, embed=D.embed_tensors(mesh, ck), last=last, max_pos=N)
    pf.warmup(False); pf.warmup(True)
    perm = np.random.default_rng(1).permutation(blocks)
    ids = np.resize(text, N)
    hid = lambda: torch.stack([ttnn.to_torch(t)[0, 0, 0] for t in ttnn.get_device_tensors(last)])  # noqa: E731

    LAYERS = (0, 1, 3, 11, 26, 27, 47, 51)  # whose K, V are compared (a read brings the whole pool); the hidden state depends on all

    def tiles(phys):  # the suffix's KV blocks, all chips
        return [KV.read(kv[l])[:, torch.as_tensor(phys.copy())] for l in LAYERS]

    for p in prefixes:
        n, other = p + S, ids[5000:5120]
        used, spare = perm[: -(-n // 128)], perm[-(-n // 128) :]
        for a in range(0, n, 512):
            pf.submit([(ids[a : min(n, a + 512)], a, used)], 0)
        h, first = hid(), {}
        ok &= all(torch.equal(h[0], x) for x in h)
        for start in (p, p - 384):
            first[start] = tiles(used[start // 128 :])
        sha = hashlib.sha256(h.numpy().tobytes())
        for t in first[p]:
            sha.update(t.float().numpy().tobytes())
        print(f"SUFFIX prefix {p}: full prefill of {n} tokens, checksum {sha.hexdigest()[:16]}", flush=True)
        for start, chunk, how in ((p, 512, "alone"), (p, 256, "between"), (p, 128, "alone"), (p - 384, 512, "alone"), (p - 384, 256, "same call")):
            k = -(-n // 128) - start // 128
            table = np.concatenate([used[: start // 128], spare[:k]])
            for a in range(start, n, chunk):
                row = (ids[a : min(n, a + chunk)], a, table)
                if how == "same call":
                    pf.submit([(other, 0, spare[k:]), row], 1)
                else:
                    pf.submit([row], 0)
                    if how == "between" and a + chunk < n:
                        pf.submit([(other, 0, spare[k:])], 0)
            same_h = torch.equal(hid(), h)
            diff = [l for l, x, y in zip(LAYERS, tiles(spare[:k]), first[start]) if not torch.equal(x, y)]
            ok &= same_h and not diff
            print(f"SUFFIX prefix {p}: from {start} in chunks of {chunk}, another request {how}: hidden same bits {same_h}, layers whose K, V differ {diff}", flush=True)
finally:
    close_mesh(mesh)
print("SUFFIX", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
