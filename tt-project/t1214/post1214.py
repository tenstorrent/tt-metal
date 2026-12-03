"""post1214.py: task #1214's table and the inputs of its conclusion, on CPU, from the device reads kept by
drive_t1214.py (<name>.fwd.npz of arms b, a and f) and ComfyUI's kept forwards (task 1188's reference, read in place).
It applies RULE.txt and RULE-EXT-F.txt of the output folder as written (their names: s_N, c_N, x_N, X_N, v_N, o_N,
o'_N, PCC_N, e_N, y_N, G_N, the split start + OWN + FED + STEP, R1-R3, V1-V6) and writes TABLE.txt, numbers.json and
conclusion-inputs.txt there. Forwards are named 1..49 in prose; N = 0..48 is the index of ComfyUI's files.

The kept .npy and .npz files are data: run with python -I from another folder; every load has allow_pickle off.
  python -I post1214.py --out <job out folder> --ref <reference folder> --twin <job 345's .lat.npy> --dest <folder>
  python -I post1214.py --selftest <scratch folder> --ref <reference folder>   (made-up device data, three cases)
"""
import argparse
import hashlib
import json
import os

import numpy as np

S3_SHA = "4314878cd7ecdff9554f96f7258fc7ff6b19fc6eef0f434b0a52ef9a60b65776"
COMMIT = "b6a77fd244e6"
LEAF = "comfy_pruned_s3_40225724328_resident_adaln"
BOX = (24, 88, 200, 168)  # the hedgehog box x, y, w, h in pixels of the 448x256 picture
CELL = 16  # pixels of one latent cell
N_FWD = 49
REQUEST_ENV = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
SHOW = (1, 5, 10, 20, 30, 40, 45, 49)  # forwards of the one-line growth curve


def load(path):
    return np.load(path, allow_pickle=False)


def nrm(a):
    return float(np.sqrt(np.sum(np.square(np.asarray(a, dtype=np.float64)))))


def pcc(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def cos(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def rel(a, b):
    return nrm(np.asarray(a, dtype=np.float64) - b) / nrm(b)


def bf16(x, nearest=True):
    """float32 values rounded to bfloat16 (the top 16 bits of a float32): to nearest even, or cut (toward zero)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    if nearest:
        u = u + 0x7FFF + ((u >> 16) & 1)
    return (u & 0xFFFF0000).astype(np.uint32).view(np.float32)


def is_bf16(x):
    return float(np.mean((np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) & 0xFFFF) == 0))


def time_shift_sigma(sig, a, b):  # ComfyUI's audio sigma from the video sigma (comfy/ldm/minimax/model.py), a = 12, b = 3
    base = sig / (a + sig * (1.0 - a))
    return b * base / (1.0 + (b - 1.0) * base)


def audio_rows(x):
    return x[0].transpose(1, 2, 0).reshape(-1, x.shape[1])


def patch_index(shape, patch=2):  # the self-test's own map from rows to the flat (1, C, F, H, W) layout
    _, ch, fr, hh, ww = shape
    f, py, px = np.meshgrid(np.arange(fr), np.arange(hh // patch), np.arange(ww // patch), indexing="ij")
    c, dy, dx = np.meshgrid(np.arange(ch), np.arange(patch), np.arange(patch), indexing="ij")
    f, py, px = (a.reshape(-1, 1) for a in (f, py, px))
    c, dy, dx = (a.reshape(1, -1) for a in (c, dy, dx))
    return (c * (fr * hh * ww) + f * (hh * ww) + (patch * py + dy) * ww + (patch * px + dx)).astype(np.int64)


def reference(ref, index, n):
    """ComfyUI's kept forwards as our rows, float64."""
    vrows = lambda name: load(f"{ref}/{name}.npy").astype(np.float64).reshape(-1)[index]
    arows = lambda name: audio_rows(load(f"{ref}/{name}.npy").astype(np.float64))
    r = {"s": load(f"{ref}/sigmas.npy").astype(np.float64)}
    assert r["s"].shape == (n + 1,), r["s"].shape
    r["x"] = np.stack([vrows(f"x-in-{N}-video") for N in range(n)])
    r["X"] = np.stack([vrows(f"x0-{N}-video") for N in range(n)])
    r["final"] = vrows("latent-video")
    r["xnext"] = np.concatenate([r["x"][1:], r["final"][None]])
    r["c"] = r["s"][:-1] - r["s"][1:]
    r["v"] = (r["X"] - r["x"]) / r["s"][:n, None, None]
    r["ax_raw"] = np.stack([arows(f"x-in-{N}-audio") for N in range(n)])
    r["aX"] = np.stack([arows(f"x0-{N}-audio") for N in range(n)]) / 4.0
    r["afinal"] = arows("latent-audio")
    r["anoise"] = arows("noise-audio")
    r["vnoise"] = vrows("noise-video")
    return r


def subsets(index, shape):
    _, ch, fr, hh, ww = (int(v) for v in shape)
    frame = (index // (hh * ww)) % fr
    row, col = (index // ww) % hh, index % ww
    x0, y0, w, h = BOX
    cx, cy = CELL * col + CELL // 2, CELL * row + CELL // 2
    box = (cx >= x0) & (cx < x0 + w) & (cy >= y0) & (cy < y0 + h)
    out = [(f"f{k}", frame == k) for k in range(fr)] + [("box", box), ("rest", ~box)]
    cells = len(np.unique((row * ww + col)[box]))
    return out, cells, hh * ww


def read_records(out, name):
    rec = json.load(open(f"{out}/{name}.json"))
    loads = [json.loads(x) for x in open(f"{out}/setup.jsonl") if x.strip()]
    mine = [x for x in loads if x.get("kind") == "load" and str(x.get("job")) == str(rec.get("job"))]
    return rec, (mine[-1] if mine else None)


def check_v1(rec, ld, npz, ref_s, n):
    """V1 for one pass: the load record and the request's record."""
    why = []
    if ld is None:
        return ["no load record of the pass's job"]
    ok = lambda cond, text: why.append(text) if not cond else None
    ok(str(ld.get("commit", "")).startswith(COMMIT), f"commit {ld.get('commit')}")
    ok(ld.get("weights") == S3_SHA, f"weights {ld.get('weights')}")
    ok(ld.get("transformer_layout") == "comfy_pruned", f"layout {ld.get('transformer_layout')}")
    cache = ld.get("transformer_cache") or []
    ok(len(cache) >= 1 and all(c.get("subfolder") == LEAF and c.get("cache") == "read" for c in cache), f"leaf {cache}")
    ap = ld.get("applied") or {}
    ok(ld.get("four_off") is True and str(ap.get("use_fused_agmm")) == "True" and str(ap.get("agmm_pins")) == "False"
       and all(str(ap.get(k, "")).endswith("HiFi4") for k in ("ff1_fidelity", "qkv_fidelity", "sdpa_fidelity")), f"switches {ap}")
    ok((ld.get("video_shift", rec.get("video_shift")), ld.get("audio_shift", rec.get("audio_shift"))) == (12.0, 3.0), "shifts")
    ok(rec.get("env_set_by_driver") == REQUEST_ENV, f"request env {rec.get('env_set_by_driver')}")
    ok(rec.get("pattern_ran") == "d" * n and rec.get("lowres_forwards") == 0 and rec.get("sparse_forwards") == 0
       and rec.get("refine_forwards") == 0, f"pattern {rec.get('pattern_ran')}")
    ok(not any(rec.get("step_cache") or []), f"step cache {rec.get('step_cache')}")
    ok(set(rec.get("sampler") or []) == {"euler"}, f"sampler {rec.get('sampler')}")
    ok(rec.get("four_off") is True, "four_off at the request")
    ok((rec.get("noise") or {}).get("result") == "replaced", "start noise not the reference's")
    ok(rec.get("warnings") == [], f"driver warnings {rec.get('warnings')}")
    dv = float(np.abs(npz["sigmas_v"] - ref_s).max())
    da = float(np.abs(npz["sigmas_a"] - time_shift_sigma(ref_s, 12.0, 3.0)).max())
    ok(dv <= 1e-6 and da <= 1e-6, f"sigma lists differ: video {dv:.2e}, audio {da:.2e}")
    return why, dv, da


def check_v4(rec, npz, n, fed):
    why = []
    ok = lambda cond, text: why.append(text) if not cond else None
    ok(rec.get("forward_calls") == n and rec.get("forward_calls_at_step") == list(range(1, n + 1)), f"forward calls {rec.get('forward_calls')}")
    ok(all(npz[k].shape[0] == n for k in ("in_v", "in_a", "o_v", "o_a", "af_v", "af_a")), "a read is missing")
    ok([int(v) for v in npz["fed"]] == fed and rec.get("fed") == fed, f"fed {rec.get('fed')}")
    # The output was read before the step scaled it: the step's change of the latent fits c_N * o_N far better than o_N.
    c = npz["coef_v"]
    d = npz["af_v"].astype(np.float64) - npz["in_v"]
    scaled = [nrm(d[N] - c[N] * npz["o_v"][N]) for N in range(n)]
    raw = [nrm(d[N] - npz["o_v"][N].astype(np.float64)) for N in range(n)]
    ok(all(a < b for a, b in zip(scaled, raw)), "an output looks read after the step scaled it")
    return why


def compute(out, ref, twin, label="s3.d", n=N_FWD):
    name = lambda arm: f"{label}-ex4r-r-f{n}-{arm}-s44"
    B, A = load(f"{out}/{name('b')}.fwd.npz"), load(f"{out}/{name('a')}.fwd.npz")
    F = load(f"{out}/{name('f')}.fwd.npz") if os.path.exists(f"{out}/{name('f')}.fwd.npz") else None
    index, shape = B["video_index"], B["ref_shape"]
    assert np.array_equal(index, A["video_index"]) and np.array_equal(np.sort(index.ravel()), np.arange(index.size))
    R = reference(ref, index, n)
    s, x, X, v, xnext, final = R["s"], R["x"], R["X"], R["v"], R["xnext"], R["final"]
    c = B["coef_v"].astype(np.float64)
    assert np.array_equal(c, A["coef_v"]) and np.array_equal(B["sigmas_v"], A["sigmas_v"]), "the passes' step lists differ"
    fin = nrm(final)
    num = {"n": n, "sigma": s.tolist(), "c": c.tolist(), "final_norm": fin, "files": {}}
    for arm in "baf":
        p = f"{out}/{name(arm)}.fwd.npz"
        if os.path.exists(p):
            num["files"][os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()

    # V6: ComfyUI's files obey Euler
    v6 = float(max(np.abs(xnext[N] - (x[N] + R["c"][N] * v[N])).max() for N in range(n)))
    num["V6"] = {"max_abs_diff": v6, "pass": v6 <= 1e-4}
    num["c_tree_vs_ref_max"] = float(np.abs(c - R["c"]).max())

    # pass A: each forward on ComfyUI's own input
    o, inA, afA = A["o_v"].astype(np.float64), A["in_v"].astype(np.float64), A["af_v"].astype(np.float64)
    est = x + s[:n, None, None] * o
    err = o - v
    pa = {
        "PCC": [pcc(est[N], X[N]) for N in range(n)],
        "e": [nrm(err[N]) / nrm(v[N]) for N in range(n)],
        "clean_rel": [rel(est[N], X[N]) for N in range(n)],
        "pcc_ov": [pcc(o[N], v[N]) for N in range(n)],
        "cos_next": [cos(err[N], err[N + 1]) for N in range(n - 1)] + [None],
        "feed_rel": [rel(inA[N], x[N]) for N in range(n)],
        "own_step_dev": [nrm(afA[N] - (inA[N] + c[N] * o[N])) / nrm(c[N] * o[N]) for N in range(n)],
        "own_step_ref": [rel(afA[N], x[N] + c[N] * o[N]) for N in range(n)],
        "unchanged": [float(np.mean(afA[N] == inA[N])) for N in range(n)],
        "bf16_in": is_bf16(A["in_v"]), "bf16_out": is_bf16(A["o_v"]),
    }
    num["A"] = pa
    e, PCC = np.array(pa["e"]), np.array(pa["PCC"])
    num["V3"] = {"max_rel": max(pa["feed_rel"]), "pass": max(pa["feed_rel"]) <= 0.005}

    # pass B: the free run
    op, y, ynext = B["o_v"].astype(np.float64), B["in_v"].astype(np.float64), B["af_v"].astype(np.float64)
    chain = float(max(np.abs(ynext[N] - y[N + 1]).max() for N in range(n - 1)))
    G = np.array([nrm(ynext[N] - xnext[N]) / fin for N in range(n)])
    g_start = nrm(y[0] - x[0]) / fin
    stepres = ynext - (y + c[:, None, None] * op)
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(ynext), 1e-30))) - 7)
    inc32 = (c[:, None, None].astype(np.float32) * B["o_v"]).astype(np.float32)
    emu = {}
    for key, near in (("nearest", True), ("cut", False)):
        got = bf16(B["in_v"] + bf16(inc32, near), near)
        emu[key] = [float(np.mean(got[N] == B["af_v"][N])) for N in range(n)]
    pb = {
        "G": G.tolist(), "G_start": g_start, "chain_max_abs": chain,
        "e": [nrm(op[N] - v[N]) / nrm(v[N]) for N in range(n)],
        "fed_rel": [nrm(op[N] - o[N]) / nrm(v[N]) for N in range(n)],
        "step_over_inc": [nrm(stepres[N]) / nrm(c[N] * op[N]) for N in range(n)],
        "unchanged": [float(np.mean(ynext[N] == y[N])) for N in range(n)],
        "bias_ulp": [float(np.mean(stepres[N] * np.sign(ynext[N]) / ulp[N])) for N in range(n)],
        "emu_nearest": emu["nearest"], "emu_cut": emu["cut"],
        "pcc_final": pcc(ynext[-1], final), "bf16_latent": is_bf16(B["af_v"]), "bf16_out": is_bf16(B["o_v"]),
    }
    num["B"] = pb

    # the split of the final gap
    D = ynext[-1] - final
    start = y[0] - x[0]
    own_k, fed_k = c[:, None, None] * err, c[:, None, None] * (op - o)
    run = {"OWN": np.cumsum(own_k, axis=0), "FED": np.cumsum(fed_k, axis=0), "STEP": np.cumsum(stepres, axis=0)}
    dd = float(np.sum(D * D))
    split = {"D": nrm(D) / fin, "start": {"size": nrm(start) / fin, "share": float(np.sum(start * D)) / dd}}
    for k, r in run.items():
        split[k] = {"size": nrm(r[-1]) / fin, "share": float(np.sum(r[-1] * D)) / dd,
                    "run_size": [nrm(r[N]) / fin for N in range(n)], "run_share": [float(np.sum(r[N] * D)) / dd for N in range(n)]}
    v5 = nrm(D - (start + run["OWN"][-1] + run["FED"][-1] + run["STEP"][-1])) / nrm(D)
    split["cos_pairs"] = {f"{a}/{b}": cos(run[a][-1], run[b][-1]) for a, b in (("OWN", "FED"), ("OWN", "STEP"), ("FED", "STEP"))}
    num["split"] = split
    num["V5"] = {"rel": v5, "pass": v5 <= 0.01}

    # per latent frame and under the hedgehog box
    subs, cells, all_cells = subsets(index, shape)
    num["box_cells"] = [cells, all_cells]
    per = {}
    for key, m in subs:
        per[key] = {
            "PCC": [pcc(est[N][m], X[N][m]) for N in range(n)],
            "e": [nrm(err[N][m]) / nrm(v[N][m]) for N in range(n)],
            "clean_rel": [nrm((est[N] - X[N])[m]) / nrm(X[N][m]) for N in range(n)],
            "G": [nrm((ynext[N] - xnext[N])[m]) / nrm(final[m]) for N in range(n)],
        }
    num["subsets"] = per

    # the audio stream (reported; decides nothing), in the tree's convention
    sa, sv, ca = B["sigmas_a"].astype(np.float64), B["sigmas_v"].astype(np.float64), B["coef_a"].astype(np.float64)
    a_ref = R["ax_raw"] * (sa[:n] / sv[:n])[:, None, None]
    va = (R["aX"] - a_ref) / sa[:n, None, None]
    a_next = np.concatenate([a_ref[1:], R["afinal"][None]])
    oa = A["o_a"].astype(np.float64)
    afin = nrm(R["afinal"])
    num["audio"] = {
        "euler_max_abs": float(max(np.abs(a_next[N] - (a_ref[N] + ca[N] * va[N])).max() for N in range(n))),
        "start_rel": rel(B["start_a"], a_ref[0]), "noise_rel": rel(R["ax_raw"][0], R["anoise"]),
        "PCC": [pcc(a_ref[N] + sa[N] * oa[N], R["aX"][N]) for N in range(n)],
        "e": [nrm(oa[N] - va[N]) / nrm(va[N]) for N in range(n)],
        "feed_rel": [rel(A["in_a"][N], a_ref[N]) for N in range(n)],
        "G": [nrm(B["af_a"][N] - a_next[N]) / afin for N in range(n)],
        "G_start": nrm(B["in_a"][0] - a_ref[0]) / afin,
        "pcc_final": pcc(B["af_a"][-1], R["afinal"]),
    }
    num["start_video_rel"] = rel(B["start_v"], R["vnoise"])

    # the records: V1, V2, V4
    recs = {arm: read_records(out, name(arm)) for arm in ("b", "a")}
    v1 = {}
    for arm, npz in (("b", B), ("a", A)):
        got = check_v1(recs[arm][0], recs[arm][1], npz, s, n)
        v1[arm] = {"why": got if isinstance(got, list) else got[0], "sigma_v_diff": None if isinstance(got, list) else got[1],
                   "sigma_a_diff": None if isinstance(got, list) else got[2], "job": recs[arm][0].get("job")}
    num["V1"] = {"passes": v1, "pass": all(not p["why"] for p in v1.values())}
    lat_b = load(f"{out}/{name('b')}.lat.npy").astype(np.float64)
    lat_t = load(twin).astype(np.float64)
    rows = final.shape[0]
    v2 = pcc(lat_b[-rows:], lat_t[-rows:])
    num["V2"] = {"pcc": v2, "pass": v2 >= 0.9999, "identical": bool(np.array_equal(lat_b, lat_t)),
                 "lat_vs_last_read_max_abs": float(np.abs(lat_b[-rows:] - ynext[-1]).max()),
                 "twin_pcc_vs_ref": pcc(lat_t[-rows:], final), "twin_rel_vs_ref": rel(lat_t[-rows:], final)}
    v4 = {"b": check_v4(recs["b"][0], B, n, []), "a": check_v4(recs["a"][0], A, n, list(range(1, n)))}
    # `chain` (the latent after step N against the input of forward N+1) is reported only: RULE.txt's V4 does not name
    # it, and a break that matters fails V5 (the split no longer closes).
    num["V4"] ={"why": v4, "pass": all(not w for w in v4.values())}
    num["jobs"] = {arm: {"job": recs[arm][0].get("job"), "render_s": recs[arm][0].get("render_s"),
                         "load_s": (recs[arm][1] or {}).get("load_s"), "traced": recs[arm][0].get("forwards_traced")} for arm in recs}

    # R1, R2, R3
    r1 = (PCC >= 0.99) & (e <= 0.10)
    flags = {N: [] for N in range(n)}
    ratio_b, ratio_c = [], []
    for N in range(n):
        if not r1[N]:
            flags[N].append("a")
        near = np.concatenate([e[max(0, N - 5):N], e[N + 1:N + 6]])
        ratio_b.append(float(e[N] / np.median(near)))
        if ratio_b[-1] > 3:
            flags[N].append("b")
        prev = G[N - 1] if N else g_start
        if G[N] - prev > G[-1] / 4:
            flags[N].append("d")
    for i in range(n - 4):
        m = float(np.median(e[i:i + 5]))
        rr = [m / float(np.median(e[j:j + 5])) for j in (i - 5, i + 5) if 0 <= j and j + 5 <= n]
        ratio_c.append(max(rr) if rr else None)
        if rr and max(rr) > 3:
            for N in range(i, i + 5):
                if "c" not in flags[N]:
                    flags[N].append("c")
    out_n = [N for N in range(n) if flags[N]]
    runs = []
    for N in out_n:
        if runs and N == runs[-1][1] + 1:
            runs[-1][1] = N
        else:
            runs.append([N, N])
    r3 = []
    for first, last in runs:
        rise = float(G[min(last + 1, n - 1)] - (G[first - 1] if first else g_start))
        r3.append({"first": first, "last": last, "rise": rise, "counts": rise >= G[-1] / 3,
                   "flags": sorted({f for N in range(first, last + 1) for f in flags[N]})})
    num["rule"] = {"R1": [bool(b) for b in r1], "flags": {str(N): flags[N] for N in out_n}, "runs": r3,
                   "ratio_b": ratio_b, "ratio_c": ratio_c, "ratio_b_max": max(ratio_b),
                   "ratio_c_max": max(r for r in ratio_c if r is not None),
                   "dG_max": float(max(G[N] - (G[N - 1] if N else g_start) for N in range(n))), "G48": float(G[-1])}

    # pass F (RULE-EXT-F): the free run with the step kept in float32 on the host
    if F is not None:
        of, h = F["o_v"].astype(np.float64), F["h_v"].astype(np.float64)
        cf = F["coef_v"].astype(np.float64)
        hh = F["start_v"].astype(np.float64) + np.cumsum(cf[:, None, None] * of, axis=0)
        before = np.concatenate([F["start_v"].astype(np.float64)[None], h[:-1]])
        recf, ldf = read_records(out, name("f"))
        gotf = check_v1(recf, ldf, F, s, n)
        whyf = (gotf if isinstance(gotf, list) else gotf[0]) + check_v4_f(recf, F, n)
        GF = [nrm(h[N] - xnext[N]) / fin for N in range(n)]
        pf = {"G": GF, "pcc_final": pcc(h[-1], final), "e": [nrm(of[N] - v[N]) / nrm(v[N]) for N in range(n)],
              "sum_max_abs": float(np.abs(hh - h).max()), "readback_rel": max(rel(F["in_v"][N], before[N]) for N in range(n)),
              "why": whyf, "job": recf.get("job"), "render_s": recf.get("render_s"), "ratio": GF[-1] / float(G[-1])}
        lat_f = f"{out}/{name('f')}.lat.npy"
        if os.path.exists(lat_f):
            got = load(lat_f).astype(np.float64)[-rows:]
            pf["decode_latent_pcc_ref"] = pcc(got, final)
            pf["decode_latent_vs_bf16_h"] = float(np.abs(got - bf16(F["h_v"][-1])).max())
        pf["valid"] = not whyf and pf["sum_max_abs"] <= 1e-5 and pf["readback_rel"] <= 0.005 and np.array_equal(cf, c)
        share = split["STEP"]["share"]
        if not pf["valid"]:
            pf["says"] = "not valid: no statement"
        elif share < 0.25:
            pf["says"] = "a number only (STEP's share of the final gap is under 0.25)"
        else:
            pf["says"] = ("the bfloat16 step carries it" if pf["ratio"] <= 0.5 else
                          "the bfloat16 step is not it" if pf["ratio"] >= 0.8 else "partly")
        num["F"] = pf

    # the conclusion RULE.txt gives
    valid = {k: num[k]["pass"] for k in ("V1", "V2", "V3", "V4", "V5", "V6")}
    counted = [r for r in r3 if r["counts"]]
    fwd = lambda r: f"{r['first'] + 1}" if r["first"] == r["last"] else f"{r['first'] + 1}-{r['last'] + 1}"
    jump = any("d" in fl for fl in flags.values())
    failed = [k for k in ("V1", "V2", "V3", "V4", "V6") if not valid[k]]
    if failed:
        word, why = "undecided", f"validity check {', '.join(failed)} failed"
    elif counted:
        word = "a fault at forward(s) " + ", ".join(fwd(r) for r in counted)
        why = "; ".join(f"forwards {fwd(r)} stand out (R2 {'/'.join(r['flags'])}) and G rises by {r['rise']:.4f} over them "
                        f"(a third of G_48 is {G[-1] / 3:.4f})" for r in counted)
        if len(out_n) == n and not r1.any():
            why += "; all 49 fail R1: the model as built or loaded, not one step"
    elif r1.all() and not jump:
        word = "growth of small differences"
        why = "all 49 forwards pass R1, nothing that stands out counts under R3, G has no jump"
        if valid["V5"]:
            top = max(("start", "OWN", "FED", "STEP"), key=lambda k: split[k]["share"])
            why += f"; the split's largest share of the final gap is {top} ({split[top]['share']:.2f})"
        else:
            why += "; the split does not add up (V5 fails), so which part carries the gap is undecided"
    else:
        word = "undecided"
        why = ("a forward fails R1 or stands out without carrying a third of the gap, or G jumps without counting: "
               + "; ".join(f"forwards {fwd(r)} (R2 {'/'.join(r['flags'])}, G rise {r['rise']:.4f})" for r in r3))
    num["valid"] = valid
    num["conclusion"] = {"word": word, "why": why, "stand_out": [fwd(r) for r in r3], "counted": [fwd(r) for r in counted]}
    num["curve"] = {str(k): float(G[k - 1]) for k in SHOW}
    return num


def check_v4_f(rec, npz, n):
    why = []
    if not (rec.get("forward_calls") == n and rec.get("forward_calls_at_step") == list(range(1, n + 1))):
        why.append(f"forward calls {rec.get('forward_calls')}")
    if not all(npz[k].shape[0] == n for k in ("in_v", "o_v", "af_v", "h_v", "h_a")):
        why.append("a read is missing")
    if [int(v) for v in npz["fed"]] != list(range(1, n + 1)):
        why.append(f"fed {rec.get('fed')}")
    return why


def table(num):
    n, A, B, sp, ru = num["n"], num["A"], num["B"], num["split"], num["rule"]
    s, c = num["sigma"], num["c"]
    F = num.get("F")
    yn = lambda b: "pass" if b else "FAIL"
    L = []
    add = L.append
    add("Task 1214: Sulphur 3 at 50 steps (49 forwards), each forward of the blx04 device against ComfyUI's kept forwards")
    add("(task 1188's CPU reference, ex4, seed 44, 22 frames, 448x256). Rule: RULE.txt and RULE-EXT-F.txt beside this file,")
    add("both written and hashed before any device result. Names as in RULE.txt; a forward is named 1..49, N = forward - 1")
    add("is the index of ComfyUI's files. Video stream unless said; sizes of gaps are in units of the reference's final latent.")
    add("")
    add(f"Conclusion by RULE.txt: {num['conclusion']['word']}")
    add(f"  {num['conclusion']['why']}")
    add("")
    add("Validity")
    v1 = num["V1"]["passes"]
    add(f"  V1 load and request records: {yn(num['V1']['pass'])}  (jobs: pass B {v1['b']['job']}, pass A {v1['a']['job']}; "
        f"sigma lists against the reference's: video {v1['b']['sigma_v_diff']:.1e}, audio {v1['b']['sigma_a_diff']:.1e})"
        if v1["b"]["sigma_v_diff"] is not None else f"  V1 load and request records: {yn(num['V1']['pass'])}")
    for arm, p in v1.items():
        for w in p["why"]:
            add(f"       pass {arm.upper()}: {w}")
    v2 = num["V2"]
    add(f"  V2 pass B's final latent against job 345's kept twin: PCC {v2['pcc']:.6f} (>= 0.9999) {yn(v2['pass'])}"
        f"{'; the two files are identical' if v2['identical'] else ''}; the twin against the reference: PCC {v2['twin_pcc_vs_ref']:.5f}, "
        f"relative gap {v2['twin_rel_vs_ref']:.4f}")
    add(f"  V3 pass A's feed read back against x_N: largest relative error {num['V3']['max_rel']:.5f} (<= 0.005) {yn(num['V3']['pass'])}")
    add(f"  V4 49 forwards in each pass, each output read before the step: {yn(num['V4']['pass'])}"
        f"  (the latent after step N against the input of forward N+1 in pass B: max difference {B['chain_max_abs']:.1e})")
    for arm, ws in num["V4"]["why"].items():
        for w in ws:
            add(f"       pass {arm.upper()}: {w}")
    add(f"  V5 the split adds up: |D - (start + OWN + FED + STEP)| / |D| = {num['V5']['rel']:.1e} (<= 0.01) {yn(num['V5']['pass'])}")
    add(f"  V6 ComfyUI's files obey Euler: max difference {num['V6']['max_abs_diff']:.1e} (<= 1e-4) {yn(num['V6']['pass'])}")
    add(f"  The tree's steps c_N against the reference's: max difference {num['c_tree_vs_ref_max']:.1e}. "
        f"Values read back that are exact bfloat16 numbers: latent {B['bf16_latent']:.3f}, model output {B['bf16_out']:.3f} of all values.")
    add("")
    add("Table 1. Pass A: each forward once on ComfyUI's own input x_N (R1: PCC_N >= 0.99 and e_N <= 0.10)")
    add("  PCC_N   the clean estimate x_N + s_N*o_N against X_N        e_N     |o_N - v_N| / |v_N|")
    add("  PCC(o,v) the device's output against the reference's velocity   cos>   cosine of this forward's error with the next one's")
    add("  x(b)    e_N over the median of the 5 forwards before and after (R2 b: over 3)   feed  V3's read-back error")
    add("  step    pass A's own step, reported only: |latent after the step - (latent read + c_N*o_N)| / |c_N*o_N|")
    add("  R2      a fails R1, b spike, c range, d jump of G (Table 2)")
    add(" fwd   N    sigma_N      c_N     PCC_N      e_N  PCC(o,v)    cos>   x(b)     feed    step  R1    R2")
    for N in range(n):
        cn = A["cos_next"][N]
        add(f" {N + 1:3d}  {N:2d}  {s[N]:9.6f} {c[N]:8.5f}  {A['PCC'][N]:8.6f}  {A['e'][N]:7.4f}  {A['pcc_ov'][N]:8.6f}  "
            f"{'      ' if cn is None else f'{cn:6.3f}'}  {ru['ratio_b'][N]:5.2f}  {A['feed_rel'][N]:7.5f}  {A['own_step_dev'][N]:6.3f}  "
            f"{'ok  ' if ru['R1'][N] else 'FAIL'}  {''.join(ru['flags'].get(str(N), [])) or '-'}")
    e = np.array(A["e"])
    add(f"  e_N: least {e.min():.4f} (forward {int(e.argmin()) + 1}), median {np.median(e):.4f}, largest {e.max():.4f} (forward {int(e.argmax()) + 1}); "
        f"PCC_N: least {min(A['PCC']):.6f} (forward {int(np.argmin(A['PCC'])) + 1}).")
    add(f"  R2: largest spike ratio (b) {ru['ratio_b_max']:.2f}; largest range ratio (c) {ru['ratio_c_max']:.2f} (5 forwards in a row "
        f"against the 5 just before or just after; only whole windows of 5 are compared); largest one-step rise of G {ru['dG_max']:.4f} "
        f"against a quarter of G_48 = {ru['G48'] / 4:.4f} (d).")
    if ru["runs"]:
        for r in ru["runs"]:
            add(f"  Stand out: forwards {r['first'] + 1}-{r['last'] + 1} (R2 {'/'.join(r['flags'])}); G rises by {r['rise']:.4f} over them; "
                f"R3 (a third of G_48 = {ru['G48'] / 3:.4f}): {'counts as the cause' if r['counts'] else 'does not count'}")
    else:
        add("  Stand out: none.")
    add("")
    add("Table 2. Pass B (the free run) and the split of the final gap D = y_49 - x_49 = start + OWN + FED + STEP")
    add("  G_N     |y_(N+1) - x_(N+1)| / |final latent of the reference|: the gap after forward N's step     dG   its rise in this step")
    add("  e'_N    |o'_N - v_N| / |v_N|, the free run's output against the reference's velocity (its input already differs)")
    add("  fed     |o'_N - o_N| / |v_N|: what the differing input does to the output")
    add("  st/inc  |y_(N+1) - (y_N + c_N*o'_N)| / |c_N*o'_N|: what the device's step loses, against the size of the step itself")
    add("  same    share of the latent's values the step left unchanged    bias  mean of that loss toward zero, in bfloat16 steps of the value")
    add("  near, cut  share of the stepped values that a bfloat16 step in numpy reproduces exactly (round to nearest; cut toward zero)")
    add("  OWN, FED, STEP  running sums up to this forward: size, then (after |) share of the final gap D (projection on D)")
    add(("  G^F     pass F (RULE-EXT-F): the gap of the free run whose step the driver kept in float32" if F else "  (no pass F)"))
    add(" fwd   N      G_N       dG     e'_N      fed  st/inc   same   bias   near    cut     OWN     FED    STEP |    OWN     FED    STEP" + ("     G^F" if F else ""))
    add(f"   -   -  {B['G_start']:7.5f}  (before forward 1: start = y_0 - x_0, share of D {sp['start']['share']:.3f})")
    for N in range(n):
        dG = B["G"][N] - (B["G"][N - 1] if N else B["G_start"])
        add(f" {N + 1:3d}  {N:2d}  {B['G'][N]:7.5f}  {dG:7.5f}  {B['e'][N]:7.4f}  {B['fed_rel'][N]:7.4f}  {B['step_over_inc'][N]:6.3f}  "
            f"{B['unchanged'][N]:5.3f}  {B['bias_ulp'][N]:5.2f}  {B['emu_nearest'][N]:5.3f}  {B['emu_cut'][N]:5.3f}  "
            f"{sp['OWN']['run_size'][N]:6.4f}  {sp['FED']['run_size'][N]:6.4f}  {sp['STEP']['run_size'][N]:6.4f} | "
            f"{sp['OWN']['run_share'][N]:6.3f}  {sp['FED']['run_share'][N]:6.3f}  {sp['STEP']['run_share'][N]:6.3f}"
            + (f"  {F['G'][N]:7.5f}" if F else ""))
    add(f"  At the end: |D| = {sp['D']:.5f} (G_48); PCC of pass B's final latent against the reference's {B['pcc_final']:.5f}.")
    add("  part    size    share of D")
    for k in ("start", "OWN", "FED", "STEP"):
        add(f"  {k:5s} {sp[k]['size']:7.5f}  {sp[k]['share']:7.3f}")
    add(f"  sum of shares {sum(sp[k]['share'] for k in ('start', 'OWN', 'FED', 'STEP')):.3f}; cosines between the parts: "
        + ", ".join(f"{k} {v:.2f}" for k, v in sp["cos_pairs"].items()))
    add(f"  Growth curve, G after forward {', '.join(str(k) for k in SHOW)}: " + ", ".join(f"{num['curve'][str(k)]:.4f}" for k in SHOW))
    add("")
    if F:
        add("Pass F (RULE-EXT-F.txt): the free run with the Euler step kept in float32 by the driver, same job")
        add(f"  valid: {yn(F['valid'])} (49 forwards; the driver's sum recomputed: max difference {F['sum_max_abs']:.1e} (<= 1e-5); "
            f"the latent read back before each forward against h_N: {F['readback_rel']:.5f} (<= 0.005))")
        for w in F["why"]:
            add(f"       {w}")
        add(f"  G^F_48 = {F['G'][-1]:.5f} against pass B's G_48 = {B['G'][-1]:.5f}: ratio {F['ratio']:.3f}  "
            f"(<= 0.5 'the bfloat16 step carries it', >= 0.8 'is not it')")
        add(f"  PCC of the final latent against the reference's: pass F {F['pcc_final']:.5f}, pass B {B['pcc_final']:.5f}"
            + (f"; the latent the decode took in pass F {F['decode_latent_pcc_ref']:.5f}" if "decode_latent_pcc_ref" in F else ""))
        add(f"  STEP's share of the final gap in pass B: {sp['STEP']['share']:.3f}. RULE-EXT-F says: {F['says']}")
        add(f"  Pass F's output error |o''_N - v_N| / |v_N|: median {np.median(F['e']):.4f}, largest {max(F['e']):.4f}")
        add("")
    per = num["subsets"]
    keys = list(per)
    head = " fwd   N  " + "  ".join(f"{k:>8s}" for k in keys)
    cells = num["box_cells"]
    for title, field, fmt in (
        ("Table 3. e_N per latent frame (f0..f6) and under the hedgehog box against the rest (pass A)", "e", "{:8.4f}"),
        ("Table 4. PCC_N per latent frame and under the box against the rest (pass A)", "PCC", "{:8.5f}"),
        ("Table 5. Relative error of the clean estimate, |x_N + s_N*o_N - X_N| / |X_N|, per latent frame and box (pass A)", "clean_rel", "{:8.5f}"),
        ("Table 6. G_N per latent frame and under the box against the rest (pass B; each against the reference's final latent there)", "G", "{:8.5f}"),
    ):
        add(title)
        if field == "e":
            add(f"  box: the latent cells whose centre lies in (x {BOX[0]}, y {BOX[1]}, w {BOX[2]}, h {BOX[3]}): {cells[0]} of {cells[1]} cells of a frame")
        add(head)
        for N in range(n):
            add(f" {N + 1:3d}  {N:2d}  " + "  ".join(fmt.format(per[k][field][N]) for k in keys))
        add("")
    au = num["audio"]
    add("Table 7. The audio stream (reported; it decides nothing). In the tree's convention: latent x-in-N-audio * s_a/s_v,")
    add(f"  clean estimate x0-N-audio / 4, its own sigma list. ComfyUI's audio files obey Euler there to {au['euler_max_abs']:.1e};")
    add(f"  the start noise against x-in-0-audio {au['noise_rel']:.1e}; the device's start against it {au['start_rel']:.1e}.")
    add(" fwd   N     PCC_N      e_N     feed      G_N")
    for N in range(n):
        add(f" {N + 1:3d}  {N:2d}  {au['PCC'][N]:8.6f}  {au['e'][N]:7.4f}  {au['feed_rel'][N]:7.5f}  {au['G'][N]:7.5f}")
    add(f"  PCC of pass B's final audio latent against the reference's {au['pcc_final']:.5f}; gap before forward 1 {au['G_start']:.5f}.")
    add("")
    add("Not covered: which block inside a forward parts first; the decode and the frames; any model but plain Sulphur 3.")
    add("Inputs (sha256): " + "; ".join(f"{k} {v[:16]}" for k, v in num["files"].items()))
    return "\n".join(L) + "\n"


def plain(v):  # numpy scalars in numbers.json
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def write(num, dest):
    os.makedirs(dest, exist_ok=True)
    for fname, text in (("TABLE.txt", table(num)), ("numbers.json", json.dumps(num, indent=1, default=plain)),
                        ("conclusion-inputs.txt", inputs(num))):
        with open(f"{dest}/{fname}.tmp", "w") as f:
            f.write(text)
        os.replace(f"{dest}/{fname}.tmp", f"{dest}/{fname}")


def inputs(num):
    B, sp, ru, F = num["B"], num["split"], num["rule"], num.get("F")
    lines = [f"conclusion: {num['conclusion']['word']}", f"why: {num['conclusion']['why']}",
             "validity: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in num["valid"].items()),
             f"R1: {sum(ru['R1'])} of {num['n']} forwards pass; e_N median {np.median(num['A']['e']):.4f}, largest {max(num['A']['e']):.4f}; "
             f"PCC_N least {min(num['A']['PCC']):.6f}",
             f"stand out: {num['conclusion']['stand_out'] or 'none'}; counted under R3: {num['conclusion']['counted'] or 'none'}",
             "growth curve, G after forward " + ", ".join(f"{k}: {v:.4f}" for k, v in num["curve"].items()),
             "split (size, share of D): " + "; ".join(f"{k} {sp[k]['size']:.4f}, {sp[k]['share']:.3f}" for k in ("start", "OWN", "FED", "STEP")),
             f"pass B final latent against the reference: PCC {B['pcc_final']:.5f}, G_48 {B['G'][-1]:.5f}"]
    if F:
        lines.append(f"pass F: G^F_48 {F['G'][-1]:.5f} (ratio {F['ratio']:.3f}), PCC {F['pcc_final']:.5f}, valid {F['valid']}: {F['says']}")
    return "\n".join(lines) + "\n"


def selftest(root, ref):
    """Made-up device data from the reference's own files: the outcome of each case is known beforehand."""
    shape = load(f"{ref}/noise-video.npy").shape
    index = patch_index(shape)
    n = N_FWD
    R = reference(ref, index, n)
    s = R["s"]
    c = (s[:-1] - s[1:]).astype(np.float64)
    sa = time_shift_sigma(s, 12.0, 3.0)
    ca = sa[:-1] - sa[1:]
    rms = float(np.sqrt(np.mean(R["v"] ** 2)))
    a_ref = R["ax_raw"] * (sa[:n] / s[:n])[:, None, None]
    va = (R["aX"] - a_ref) / sa[:n, None, None]
    results = {}
    for case, bad, size, want in (("growth", (), 0.0, "growth of small differences"),
                                  ("range", range(40, 46), 0.6, "a fault at forward(s)"),
                                  ("spike", (5,), 0.6, "undecided")):
        rng = np.random.default_rng(7)
        out = f"{root}/{case}/out"
        os.makedirs(out, exist_ok=True)
        noise = rng.standard_normal(R["v"].shape) * rms
        extra = np.zeros(n)
        extra[list(bad)] = size
        model = lambda N, lat: R["v"][N] + (0.02 + extra[N]) * noise[N] + 0.5 * (lat - R["x"][N])
        common = dict(sigmas_v=s, sigmas_a=sa, coef_v=c, coef_a=ca, video_index=index, ref_shape=np.array(shape),
                      at_step=np.arange(1, n + 1), start_v=R["vnoise"].astype(np.float32), start_a=R["anoise"].astype(np.float32))
        aud = dict(in_a=bf16(a_ref), o_a=bf16(va), af_a=bf16(np.concatenate([a_ref[1:], R["afinal"][None]])))
        # pass A
        inA = bf16(R["x"])
        oA = np.stack([bf16(model(N, inA[N].astype(np.float64))) for N in range(n)])
        afA = np.stack([bf16(inA[N] + bf16(np.float32(c[N]) * oA[N])) for N in range(n)])
        np.savez(f"{out}/s3.d-ex4r-r-f{n}-a-s44.fwd.npz", in_v=inA, o_v=oA, af_v=afA, fed=np.arange(1, n), **aud, **common)
        # pass B and pass F
        for arm in "bf":
            lat, host = bf16(R["x"][0]), R["x"][0].astype(np.float32)
            ins, outs, afs, hs = [], [], [], []
            for N in range(n):
                ins.append(lat)
                outs.append(bf16(model(N, lat.astype(np.float64))))
                afs.append(bf16(lat + bf16(np.float32(c[N]) * outs[-1])))
                host = (host + np.float32(c[N]) * outs[-1]).astype(np.float32)
                hs.append(host)
                lat = afs[-1] if arm == "b" else bf16(host)
            keep = dict(in_v=np.stack(ins), o_v=np.stack(outs), af_v=np.stack(afs), **aud, **common)
            if arm == "f":
                keep.update(h_v=np.stack(hs), h_a=aud["af_a"], fed=np.arange(1, n + 1))
            else:
                keep.update(fed=np.array([], dtype=np.int64))
            np.savez(f"{out}/s3.d-ex4r-r-f{n}-{arm}-s44.fwd.npz", **keep)
            np.save(f"{out}/s3.d-ex4r-r-f{n}-{arm}-s44.lat.npy", np.concatenate([np.zeros((112, 96), np.float32), lat]))
        for arm, fed in (("b", []), ("a", list(range(1, n))), ("f", list(range(1, n + 1)))):
            json.dump({"job": "0", "env_set_by_driver": REQUEST_ENV, "pattern_ran": "d" * n, "lowres_forwards": 0, "sparse_forwards": 0,
                       "refine_forwards": 0, "step_cache": [0.0], "sampler": ["euler"], "four_off": True, "noise": {"result": "replaced"},
                       "warnings": [], "forward_calls": n, "forward_calls_at_step": list(range(1, n + 1)), "fed": fed, "render_s": 0.0,
                       "video_shift": 12.0, "audio_shift": 3.0, "forwards_traced": [False]},
                      open(f"{out}/s3.d-ex4r-r-f{n}-{arm}-s44.json", "w"))
        with open(f"{out}/setup.jsonl", "w") as f:
            f.write(json.dumps({"job": "0", "kind": "load", "commit": COMMIT + "0" * 28, "weights": S3_SHA, "transformer_layout": "comfy_pruned",
                                "transformer_cache": [{"subfolder": LEAF, "cache": "read"}], "four_off": True, "load_s": 0.0,
                                "applied": {"agmm_pins": "False", "use_fused_agmm": "True", "ff1_fidelity": "MathFidelity.HiFi4",
                                            "qkv_fidelity": "MathFidelity.HiFi4", "sdpa_fidelity": "MathFidelity.HiFi4"}}) + "\n")
        num = compute(out, ref, f"{out}/s3.d-ex4r-r-f{n}-b-s44.lat.npy")
        write(num, f"{root}/{case}/dest")
        results[case] = (num["conclusion"]["word"], want, num["valid"], num["split"]["STEP"]["share"], num["F"]["says"], num["F"]["ratio"])
        print(case, "->", num["conclusion"]["word"], "|", num["conclusion"]["why"])
        print("   valid", num["valid"], "F:", num["F"]["says"], round(num["F"]["ratio"], 3), "valid", num["F"]["valid"])
    bad = [k for k, r in results.items() if not r[0].startswith(r[1]) or not all(r[2].values())]
    print("SELFTEST", "ok" if not bad else f"FAILED {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--twin")
    ap.add_argument("--dest")
    ap.add_argument("--selftest")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest(a.selftest, a.ref))
    num = compute(a.out, a.ref, a.twin)
    write(num, a.dest)
    print(open(f"{a.dest}/conclusion-inputs.txt").read())
