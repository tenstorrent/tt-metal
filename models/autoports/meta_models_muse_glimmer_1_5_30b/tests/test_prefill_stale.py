"""Old contents of KV blocks never reach a prefill's numbers. Every K, V outside the cached prefix is filled with +-1e30 (exp of such a score is inf or 0):
a full prefill into such blocks, and a suffix whose cached prefix ends in the middle of a block (the caller rounds the start down to
the block, generator_vllm.py; the block holds 37 valid tokens, old contents behind them), must give the bits of a prefill into zeroed blocks.
Control: the same values in one block of the prefix must change the hidden state, or the test could not see them."""
import json, sys
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, kv as KV, layout as L, prefill as P
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_prefill_layer import WORK

p, n, part, blocks = 4096, 4096 + 700, 37, 96
ids = np.asarray(json.load(open(f"{WORK}/ref/long32k/texts.json"))[0]["ids"])[:n]
ck, ok, mesh = L.Checkpoint(), True, open_mesh()
try:
    w = [{k: L.upload(mesh, lambda: 1 / 0, "bfp8", f"{WORK}/tt_cache/l{l:02d}.{k}") for k in "AM"} for l in range(L.LAYERS)]
    kv = [KV.allocate(mesh, blocks) for _ in range(L.LAYERS)]
    last = ttnn.from_torch(torch.zeros(1, 1, 1, L.H), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    pf = P.Prefill(mesh, ck, w, kv, embed=D.embed_tensors(mesh, ck), last=last, max_pos=8192)
    pf.warmup(False); pf.warmup(True)
    nb, perm = -(-n // 128), np.random.default_rng(2).permutation(blocks)
    A, B = perm[:nb].copy(), perm[nb : 2 * nb].copy()
    sign = torch.where(torch.rand(2, blocks, 32, 32, 32, generator=torch.Generator().manual_seed(0)) < 0.5, -1.0, 1.0)
    old = sign * 1e30

    def store(t, data):  # [2 KV heads, blocks, 32, 32, 32] over one layer's pool, the layout of KV.allocate
        x = data.reshape(2, blocks // 8, 8, 32, 32, 32).permute(0, 1, 3, 4, 2, 5).reshape(2, 1, blocks * 128, 256).repeat_interleave(2, 0)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)), t)

    def go(start, chunk, table):
        for a in range(start, n, chunk):
            pf.submit([(ids[a : min(n, a + chunk)], a, table)], 0)
        return torch.stack([ttnn.to_torch(t)[0, 0, 0] for t in ttnn.get_device_tensors(last)])

    def check(what, h, table):
        global ok
        diff = [l for l in range(L.LAYERS) if not torch.equal(KV.read(kv[l])[:, torch.as_tensor(table)], ref[l])]
        same = torch.equal(h, h0)
        ok &= same and not diff
        print(f"STALE {what}: hidden same bits {same}, layers whose K, V differ {diff}", flush=True)

    h0 = go(0, 512, A)
    ref = [KV.read(t)[:, torch.as_tensor(A)] for t in kv]  # [chips, nb, 32 tiles, 32, 32]
    ok &= bool(torch.isfinite(h0).all())
    for t in kv:
        store(t, old)
    got = KV.read(kv[0])[:, torch.as_tensor(B)]
    ok &= float(got.abs().min()) > 1e29
    print(f"STALE old contents on the device: |x| {got.abs().min():.2e} .. {got.abs().max():.2e}", flush=True)
    check("full prefill into old blocks", go(0, 512, B), B)

    def prefix(upto):  # table B: the first `upto` tokens valid, everything else in the pool old
        for l, t in enumerate(kv):
            d = old.clone()
            k, v = KV.unpack(ref[l][[0, 2]].reshape(-1, 32, 32, 32))
            ko, vo = KV.unpack(old[:, torch.as_tensor(B)].reshape(-1, 32, 32, 32))
            for x, o in ((k, ko), (v, vo)):
                x.view(2, nb * 128, 128)[:, upto:] = o.view(2, nb * 128, 128)[:, upto:]
            d[:, torch.as_tensor(B)] = KV.pack(k, v).reshape(2, nb, 32, 32, 32)
            store(t, d)

    for chunk in (512, 256, 128):
        prefix(p + part)
        check(f"suffix from {p + part}, rounded down to {p}, chunks of {chunk}", go(p, chunk, B), B)
    prefix(p - 128)  # the control: the last block of the prefix holds old contents
    seen = not torch.equal(go(p, 512, B), h0)
    ok &= seen
    print(f"STALE control: old contents inside the prefix change the hidden state: {seen}", flush=True)
finally:
    close_mesh(mesh)
print("STALE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
