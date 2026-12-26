"""Tokens per step of the device's drafts on the texts of reference/draft_accept.py. args: file of texts, tag to save under, K,.. [weights: rest,
feed-forward,head,fidelity; several sets divided by /, saved under TAG.844 and so on]. A fifth argument: the program's rows (8: K 7, 3). The context K, V are the program's own (stage A, 16 tokens a launch, fp32 taps); then
one draft per start position. Compare with: reference/draft_accept.py report --variants raw --skip 300 --ks 3 7 15 --file F --tag TAG"""
import json, os, sys, time
import numpy as np, torch, ttnn
from safetensors.torch import load_file, save_file
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft import PT, REF, Rig
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import draft as DR
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh


def inputs(rig, vpos, npos, lead, tok):
    i32 = lambda x: torch.tensor(x, dtype=torch.int32)
    D.l1_sharded(rig.mesh, rig.all, torch.cat([i32(vpos), i32([0] * 32)]).expand(1, len(rig.all), 1, 48), ttnn.uint32, into=rig.pos)
    D.l1_sharded(rig.mesh, [D.HUBS[1]], torch.cat([i32(npos), i32(lead)]).reshape(1, 1, 1, 32), ttnn.uint32, into=rig.state)
    rec = torch.zeros(1, 1, 1, 128, dtype=torch.int32); rec[..., 32:48] = i32(npos); rec[..., 48:64] = i32(tok)
    D.l1_sharded(rig.mesh, [DR.WALK], rec, ttnn.uint32, into=rig.record)


def run(mesh, file, tag, ks, dtypes):
    ck = L.Checkpoint(); R = int(sys.argv[5]) if len(sys.argv) > 5 else 16; rig = Rig(mesh, ck, dtypes=dtypes, rows=R); A, B = rig.draft("A"), rig.draft("B5H"); (out := f"{REF}{tag}") and os.makedirs(out, exist_ok=True); sums = {k: [0.0, 0.0] for k in ks}
    t = torch.zeros(1, 1, 64, R * PT, dtype=torch.int32)  # every row: block j at physical block j
    for u in range(R):
        for j in range(128): t[0, 0, (j + 4 * u) % 64, u * PT + j // 64] = j
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), rig.table)
    A.set_starts([0] * 16); B.set_starts([0] * 16)
    for text in json.load(open(REF + file)):
        name = text["name"]; ref = f"{REF}d_fp32/{name}.safetensors"
        if not os.path.exists(ref): continue
        t0 = time.time(); r = load_file(ref); f = load_file(f"{REF}fp32/{name}.safetensors"); feats, ids = f["feats"].float(), f["ids"].long(); T = len(ids); starts = r["starts"].tolist(); assert T <= 16384
        for p in range(0, T, R):
            v = [q if q < T else -1 for q in range(p, p + R)] + [-1] * (16 - R); x = torch.zeros(R, feats.shape[1]); x[: T - p] = feats[p : p + R]
            D.l1_sharded(mesh, rig.st, x.reshape(R, 5, 26, 256).permute(2, 1, 0, 3).reshape(1, 26, 5 * R, 256), ttnn.bfloat16, ttnn.Tile((R, 32)), into=rig.taps)
            inputs(rig, v, list(range(p + R, p + R + 16)), [0] * 16, [0] * 16); A.run()
        ttnn.synchronize_device(mesh); t1 = time.time(); res = dict(r); line = []
        for K in ks:
            n, G = K + 1, R // (K + 1); w = torch.zeros(len(starts), K, dtype=torch.int64)
            for i in range(0, len(starts), G):
                s = (starts[i : i + G] + [starts[-1]] * G)[:G]; npos = [q + j for q in s for j in range(n)] + [-1] * (16 - R)
                inputs(rig, [-1] * 16, npos, [g * n for g in range(G) for _ in range(n)] + [0] * (16 - R), [int(ids[q]) if j == 0 else 201818 for q in s for j in range(n)] + [201818] * (16 - R)); B.run()
                rec = ttnn.to_torch(ttnn.get_device_tensors(rig.record)[0]).reshape(-1)[48 : 48 + R].reshape(G, n)[:, 1:].long(); w[i : i + G] = rec[: len(starts) - i]
            res[f"walk_raw_{K}"] = w; act = ids[torch.tensor(starts)[:, None] + torch.arange(1, K + 1)]
            acc = lambda x: 1 + (x == act).long().cumprod(-1).sum(-1).float().mean()
            for i, x in enumerate((w, r[f"walk_raw_{K}"])): sums[K][i] += float(acc(x))
            line.append(f"K {K}: {acc(w):.3f} (fp32 {acc(r[f'walk_raw_{K}']):.3f}), drafts equal {float((w == r[f'walk_raw_{K}']).float().mean()):.3f}")
        save_file(res, f"{out}/{name}.safetensors"); print(f"OUT {name}: {T} tokens, {len(starts)} starts, {t1 - t0:.0f} + {time.time() - t1:.0f} s; " + "; ".join(line), flush=True)
    ok = all(a >= 0.95 * b > 0 for a, b in sums.values())
    print(f"OUT {'PASS' if ok else 'FAIL'}: tokens per step over fp32's (at least 0.95): " + ", ".join(f"K {k}: {a / max(b, 1e-9):.3f}" for k, (a, b) in sums.items()), flush=True)
    return ok



if __name__ == "__main__":
    mesh = open_mesh(); ok = []
    try:
        for w in sys.argv[4].split("/") if len(sys.argv) > 4 else ["bfp8,bfp8,bfp8"]:
            print(f"OUT weights {w}", flush=True); ok.append(run(mesh, sys.argv[1], sys.argv[2] + "." + "".join(x[-1] if x[0] == "b" else x for x in w.split(",")), [int(k) for k in sys.argv[3].split(",")], tuple(w.split(","))))
    finally: close_mesh(mesh)
    print("OUT done"); sys.exit(0 if ok and all(ok) else 1)
