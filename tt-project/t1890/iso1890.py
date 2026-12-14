#!/usr/bin/env python3
"""Task 1890 parts B and C on CPU (no device): policy isolation, device-mask check, text + sound sink read.

Input: the compact files of one capture of drive1890.py (host block sums of Q and K over the real rows, the device's
block means, mask words and route constants, the packed layout), or task 1880's saved fixture.

"us"  = our route: the lines of torch_reference after the pooling (test_sol_prepass_minimax_h3.py:61-72) with the
        constants of build_constants / route_factors. SolGeometry and those two functions are compiled from the source
        text of sol_prepass.py at origin/ltx-rt bd5ff4ccf50e (a saved blob; nothing of them is retyped here).
"nv"  = the torch transcription of NVIDIA's Triton kernels in tt-project/t1880/route_cmp1880.py (NVlabs/Sana branch
        sol-engine, commit b4f23614124d; read, not run: a transcription, not NVIDIA's binary), imported from that file.
"dev" = what the device pre-pass produced in the capture (bf16 block means, mask words, constants on the device).

usage: iso1890.py capture <folder> <kept index> <fl2va|ref2va> <threads> | iso1890.py fixture1880 <folder> <threads>
"""
import ast
import importlib.util
import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BLOB = os.environ.get("T1890_BLOB", "/home/smarton/fasth3/data/t1890/src/sol_prepass.bd5ff4cc.py")
S, H, D, B = 8, 56, 128, 64
TAU = 1.25


def tree_code():
    """SolGeometry, build_constants and route_factors as the tree has them (source text of the blob, no ttnn)."""
    tree = ast.parse(open(BLOB).read())
    names = {"LOG2E", "VAR_EPS", "NEG", "BLOCK", "TILE"}
    defs = {"_pad32", "SolGeometry", "build_constants", "route_factors"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            body.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in defs:
            body.append(node)
    found = {getattr(n, "name", None) or n.targets[0].id for n in body}
    assert found == names | defs, sorted((names | defs) - found)
    ns = {"torch": torch, "dataclass": dataclass, "__name__": "sol_prepass_blob"}
    exec(compile(ast.Module(body=body, type_ignores=[]), BLOB, "exec"), ns)
    return ns


def route_cmp():
    spec = importlib.util.spec_from_file_location("route_cmp1880", os.path.join(HERE, "..", "t1880", "route_cmp1880.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bf16(u16):
    return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).copy())


def to_bf16(x):
    return x.to(torch.bfloat16).float()


def far(dev, host, lim):
    """Elements where the device value is further than lim from the host value."""
    return int(((dev - host).abs() > lim).sum())


def pct(a, b):
    return round(100.0 * float(a) / max(float(b), 1.0), 5)


def n(x):
    return int(x.sum())


# ----------------------------------------------------------------------------- policy isolation (hits held fixed)


def final(hit, band, sink, force_k, full_k, *, tail_us, force_us):
    """hit [Q, K, H]; band [Q, K]; sink = (query blocks [Q], key blocks [K]); force_k, full_k [K]."""
    sink_q, sink_k = sink
    pol = band | sink_k[None, :] | sink_q[:, None]
    if force_us:
        pol = pol | force_k[None, :]
    m = hit | pol[:, :, None]
    if tail_us:
        m = m & full_k[None, :, None]
    return m


def isolate(hit, band, sink_us, sink_nv, force_k, full_k):
    """One policy at a time from ours to NVIDIA's, the hits the same in every mask."""
    kw = dict(band=band, force_k=force_k, full_k=full_k)
    base = final(hit, sink=sink_us, tail_us=True, force_us=True, **kw)
    sw = {
        "sink": final(hit, sink=sink_nv, tail_us=True, force_us=True, **kw),
        "tail": final(hit, sink=sink_us, tail_us=False, force_us=True, **kw),
        "force": final(hit, sink=sink_us, tail_us=True, force_us=False, **kw),
    }
    allnv = final(hit, sink=sink_nv, tail_us=False, force_us=False, **kw)
    d = {k: base ^ v for k, v in sw.items()}
    dall = base ^ allnv
    union = d["sink"] | d["tail"] | d["force"]
    total = hit.numel()
    out = {"triples_total": total, "base_kept": n(base), "all_nvidia_policies_kept": n(allnv)}
    for k, v in d.items():
        out[k] = {
            "differ": n(v),
            "share_pct": pct(n(v), total),
            "only_ours": n(base & ~sw[k]),
            "only_nvidia": n(sw[k] & ~base),
            "block_pairs": n(v.any(-1)),
        }
    out["sink_and_tail"] = n(d["sink"] & d["tail"])
    out["sink_and_force"] = n(d["sink"] & d["force"])
    out["tail_and_force"] = n(d["tail"] & d["force"])
    out["all_three"] = n(d["sink"] & d["tail"] & d["force"])
    out["union_of_singles"] = n(union)
    # two policies switched together: what the pair changes beyond the two single differences, and what it takes back
    pairs = {
        "sink+tail": final(hit, sink=sink_nv, tail_us=False, force_us=True, **kw),
        "sink+force": final(hit, sink=sink_nv, tail_us=True, force_us=False, **kw),
        "tail+force": final(hit, sink=sink_us, tail_us=False, force_us=False, **kw),
    }
    out["pairs_switched"] = {}
    for k, v in pairs.items():
        a, b = k.split("+")
        dp, du = base ^ v, d[a] | d[b]
        out["pairs_switched"][k] = {
            "differ": n(dp),
            "only_ours": n(base & ~v),
            "only_nvidia": n(v & ~base),
            "beyond_the_two_singles": n(dp & ~du),
            "singles_taken_back": n(du & ~dp),
        }
    out["all_switched"] = {
        "differ": n(dall),
        "share_pct": pct(n(dall), total),
        "only_ours": n(base & ~allnv),
        "only_nvidia": n(allnv & ~base),
        "not_in_union": n(dall & ~union),
        "union_not_in_all": n(union & ~dall),
    }
    return out, base, allnv, d, dall, union


def rounding(hit_a, hit_b, free, band, sink, force_k, full_k):
    kw = dict(band=band, sink=sink, force_k=force_k, full_k=full_k, tail_us=True, force_us=True)
    f3 = free[:, :, None].expand_as(hit_a)
    x = hit_a ^ hit_b
    return {
        "hits_differ_all": n(x),
        "free_triples": n(f3),
        "hits_differ_free": n(x & f3),
        "free_agree_pct": pct(n(f3) - n(x & f3), n(f3)),
        "free_hit_rate_a_pct": pct(n(hit_a & f3), n(f3)),
        "free_hit_rate_b_pct": pct(n(hit_b & f3), n(f3)),
        "final_mask_differ_our_policies": n(final(hit_a, **kw) ^ final(hit_b, **kw)),
    }


def composed(hit_us, hit_nv, m_us, m_nv, margin, *, band, sink, sink_nv, force_k, full_k):
    """Every triple where ours and the transcription differ, by what makes it differ.

    arithmetic = bf16 against fp32 key means (the hits); policy = sink set, tail, forced first key block.
    margin = |score - threshold| with fp32 means.
    """
    x_pol = final(hit_us, band=band, sink=sink_nv, force_k=force_k, full_k=full_k, tail_us=False, force_us=False)
    x_ar = final(hit_nv, band=band, sink=sink, force_k=force_k, full_k=full_k, tail_us=True, force_us=True)
    dd, aa = m_us ^ m_nv, hit_us ^ hit_nv
    pp = (m_us ^ x_pol) | (x_ar ^ m_nv)  # a policy switch alone changes the word, with our hits or with NVIDIA's
    ar_only, pol_only, both = dd & ~pp, dd & ~aa, dd & aa & pp
    masked = aa & ~dd

    def marg(sel):
        v = margin[sel]
        if v.numel() == 0:
            return None
        return {"max": round(float(v.max()), 4), "median": round(float(v.median()), 4)}

    return {
        "differ": n(dd),
        "arithmetic_only": n(ar_only),
        "policy_only": n(pol_only),
        "both": n(both),
        "sum_of_the_three": n(ar_only) + n(pol_only) + n(both),
        "hits_differ": n(aa),
        "policy_masking_arithmetic": n(masked),
        "policy_masking_arithmetic_same_policy_word_both_sides": n(masked & ~pp),
        "policy_masking_arithmetic_by_one_side_only": n(masked & pp),
        "margin_abs_score_minus_threshold_fp32": {
            "arithmetic_only": marg(ar_only), "both": marg(both), "policy_masking_arithmetic": marg(masked),
            "all_hit_differences": marg(aa),
        },
        "only_ours_keeps": {"arithmetic_only": n(ar_only & m_us), "policy_only": n(pol_only & m_us), "both": n(both & m_us)},
        "only_nvidia_keeps": {"arithmetic_only": n(ar_only & m_nv), "policy_only": n(pol_only & m_nv), "both": n(both & m_nv)},
    }  # fmt: skip


# ----------------------------------------------------------------------------- one capture


def capture(folder, kept, route, threads, sink_mode="prefix"):
    assert sink_mode in ("prefix", "text_audio"), sink_mode
    torch.set_num_threads(threads)
    ns, rc = tree_code(), route_cmp()
    L2S = D**-0.5 * ns["LOG2E"]
    assert abs(L2S - rc.L2S) < 1e-12
    pre = os.path.join(folder, f"f3-k{kept:03d}-")
    ld = lambda name: np.load(pre + name)  # noqa: E731
    meta = json.load(open(os.path.join(folder, "meta.json")))
    lay = {k: np.load(os.path.join(folder, f"layout-{k}.npy")) for k in ("text_indices", "audio_indices", "video_indices", "token_tags")}
    # the sink length is the one the pipeline asked the pre-pass for (video_indices also holds the picture-condition
    # rows, so its first row is not the end of the prefix)
    reqs = {tuple(r["request"]) for r in meta["requests"]}
    assert len(reqs) == 1, reqs
    logical_n, video_start = int(lay["token_tags"].shape[0]), int(next(iter(reqs))[2])
    assert next(iter(reqs))[1] == logical_n
    qsum, ksum = torch.from_numpy(ld("q-sum.f32.npy")), torch.from_numpy(ld("k-sum.f32.npy"))
    nb = qsum.shape[1] // S
    rows = nb * B
    geo = ns["SolGeometry"](shards=S, rows=rows, logical_n=logical_n)
    nbp, nbg = geo.nb_pad, geo.n_blocks_pad
    assert geo.nb == nb and qsum.shape == (H, S * nb, D)
    rule = dict(band=1, sink_tokens=video_start, force_first_block=True, dense_prefix_queries=True)
    c = ns["build_constants"](geo, scale=D**-0.5, **rule)
    c.pop("pool_t")
    rf = ns["route_factors"](geo, **rule)
    if sink_mode == "text_audio":
        # part C on the device: the rig's block-set sink (drive1890.py under T1890_SINK=text_audio), the same
        # construction: a block with a text or sound row is a sink key block and a dense query block
        g = torch.from_numpy(np.unique(np.concatenate([lay["text_indices"], lay["audio_indices"]]) // B))
        ta_pad = torch.zeros(S, nbp, dtype=torch.bool)
        ta_pad[g // nb, g % nb] = True
        rf["sink_cols"] = ta_pad.float().reshape(1, 1, 1, nbg)
        rf["prefix_rows"] = ta_pad.float().reshape(S, 1, nbp, 1)
        c = ns["build_constants"](geo, scale=D**-0.5, **{**rule, "sink_tokens": 0})
        c.pop("pool_t")
        for s_i, b_i in torch.nonzero(ta_pad).tolist():
            c["band"][s_i, 0, b_i] = c["valid_row"].reshape(-1)
            c["sink_row"][0, 0, 0, s_i * nbp + b_i] = 1.0
    lens = geo.block_lengths()  # [S, nbp]
    n_real = int((lens > 0).sum())
    assert bool((lens.reshape(S, nbp)[:, :nb].reshape(-1)[:n_real] > 0).all()), "real blocks are not one run"
    out = {
        "case": os.path.basename(folder.rstrip("/")),
        "route": route,
        "kept_block": kept,
        "forward": meta.get("forward"),
        "source_commit": meta.get("identity", {}).get("source_commit"),
        "geometry": {
            "logical_n": logical_n, "video_start": video_start, "rows_per_shard": rows, "nb": nb, "nb_pad": nbp,
            "real_blocks": n_real, "full_blocks": int((lens >= B).sum()), "tail_rows": int(logical_n - (n_real - 1) * B),
            "requests_in_meta": meta.get("requests"),
        },
        "tau": TAU,
    }  # fmt: skip

    # --- the constants on the device against the tree's functions
    dc = {k: ld(f"const-{k}.npy") for k in ("base", "const_or", "q_full", "valid_blocks", "full_cols", "sink_cols", "prefix_rows")}
    same_tp = {k: bool((v == v[:, :1]).all()) for k, v in dc.items()}
    dc = {k: torch.from_numpy(v[:, 0].astype(np.float32)) for k, v in dc.items()}  # [S, ...]
    g_or = ((c["band"] + c["sink_row"] + c["force_row"]) > 0.5).float() * c["full_row"]  # [S,1,nbp,nbg]
    g_valid = (c["q_row"] * c["full_row"]).expand(1, 1, nbp, nbg)
    comp = dc["base"] + dc["sink_cols"] + dc["prefix_rows"]
    out["device_constants"] = {
        "same_on_the_4_mesh_rows": same_tp,
        "base_differs": n(dc["base"] != rf["base"][:, 0]),
        "q_full_differs": n(dc["q_full"] != rf["q_full"][0, 0][None]),
        "full_cols_differs": n(dc["full_cols"] != rf["full_cols"][0, 0][None]),
        "sink_cols_differs": n(dc["sink_cols"] != rf["sink_cols"][0, 0][None]),
        "prefix_rows_differs": n(dc["prefix_rows"] != rf["prefix_rows"][:, 0]),
        "const_or_is_sum_of_factors_differs": n((dc["const_or"] > 0.5) != (comp > 0.5)),
        "const_or_times_valid_vs_build_constants_differs": n(((dc["const_or"] > 0.5).float() * dc["valid_blocks"]) != (g_or[:, 0] * g_valid[0])),
        "valid_blocks_differs": n(dc["valid_blocks"] != g_valid[0, 0][None]),
        "sink_key_blocks": n(dc["sink_cols"][0]),
        "prefix_query_blocks": n(dc["prefix_rows"]),
        "forced_key_blocks": [int(x) for x in torch.nonzero(c["force_row"].reshape(-1)).flatten()],
    }  # fmt: skip

    # --- block means: host fp32 (sums over the real rows / own length) and the device's bf16
    def padded(x):  # [H, S*nb, D] -> [H, S, nbp, D]
        y = torch.zeros(H, S, nbp, D)
        y[:, :, :nb] = x.view(H, S, nb, D)
        return y

    inv = torch.where(lens > 0, 1.0 / lens.clamp(min=1), torch.zeros(()))
    qb32 = (padded(qsum) * inv[None, :, :, None]).permute(1, 0, 2, 3).contiguous()  # [S,H,nbp,D]
    kc32 = (padded(ksum) * inv[None, :, :, None]).reshape(H, nbg, D)
    qb_dev, kc_dev = bf16(ld("qbar.u16.npy")), bf16(ld("kc.u16.npy"))
    assert qb_dev.shape == qb32.shape and kc_dev.shape == kc32.shape, (qb_dev.shape, kc_dev.shape)
    pad_q = (lens == 0)[:, None, :, None].expand_as(qb_dev)
    pad_k = (lens == 0).reshape(1, nbg, 1).expand_as(kc_dev)
    ts, tb = [int(x) for x in torch.nonzero((lens > 0) & (lens < B))[0]]
    tlen = int(lens[ts, tb])
    tail_g = ts * nbp + tb
    ksum_t, qsum_t = padded(ksum)[:, ts, tb], padded(qsum)[:, ts, tb]  # [H, D]
    ktail, qtail = bf16(ld("k-tail.u16.npy")), bf16(ld("q-tail.u16.npy"))  # [H, 64, D]: real rows, then pad rows
    out["block_means"] = {
        "q_device_vs_host_rounded_to_bf16_differ_elements": n(qb_dev != to_bf16(qb32)),
        "q_elements": qb_dev.numel(),
        "q_max_abs_diff": float((qb_dev - qb32).abs().max()),
        "q_further_than_1_128": far(qb_dev, qb32, 1 / 128),
        "q_further_than_1_32": far(qb_dev, qb32, 1 / 32),
        "k_device_vs_host_rounded_to_bf16_differ_elements": n(kc_dev != to_bf16(kc32)),
        "k_elements": kc_dev.numel(),
        "k_max_abs_diff": float((kc_dev - kc32).abs().max()),
        "k_further_than_1_128": far(kc_dev, kc32, 1 / 128),
        "k_further_than_1_32": far(kc_dev, kc32, 1 / 32),
        "q_abs_mean": float(qb32.abs().mean()),
        "k_abs_mean": float(kc32.abs().mean()),
        "pad_block_means_nonzero_q": n(qb_dev[pad_q] != 0),
        "pad_block_means_nonzero_k": n(kc_dev[pad_k] != 0),
        "pad_blocks_per_shard_layout": int((lens == 0).sum()),
        "tail": {
            "shard": ts, "local_block": tb, "real_rows": tlen,
            "pad_rows_in_dump_abs_max_k": float(ktail[:, tlen:].abs().max()),
            "pad_rows_in_dump_abs_max_q": float(qtail[:, tlen:].abs().max()),
            "host_sum_vs_tail_rows_max_abs_k": float((ktail[:, :tlen].double().sum(1).float() - ksum_t).abs().max()),
            "k_device_minus_real_rows_mean_max_abs": float((kc_dev[:, tail_g] - ksum_t / tlen).abs().max()),
            "k_device_minus_sum_over_64_max_abs": float((kc_dev[:, tail_g] - ksum_t / B).abs().max()),
            "k_device_minus_mean_with_pad_rows_max_abs": float((kc_dev[:, tail_g] - ktail.mean(1)).abs().max()),
            "q_device_minus_real_rows_mean_max_abs": float((qb_dev[ts, :, tb] - qsum_t / tlen).abs().max()),
            "q_device_minus_sum_over_64_max_abs": float((qb_dev[ts, :, tb] - qsum_t / B).abs().max()),
            "k_real_rows_mean_abs_mean": float((ksum_t / tlen).abs().mean()),
        },
    }  # fmt: skip

    # --- our route in the device's layout (torch_reference after the pooling), and the device mask words
    def golden(qb, kc):
        nv = c["n_valid_blocks"]
        mean = kc.sum(dim=1, keepdim=True) / nv
        var = ((kc * kc).sum(dim=1, keepdim=True) / nv - mean * mean).clamp(min=0)
        q_raw_mean = (qb * mean[None]).sum(-1, keepdim=True)
        q_var = (qb * qb * var[None]).sum(-1, keepdim=True)
        thr = q_raw_mean * L2S + TAU * torch.sqrt(q_var * L2S * L2S + ns["VAR_EPS"])
        scores = (qb @ kc[None].transpose(2, 3)) * L2S
        hits = scores > thr
        exact = hits.float() + c["band"] + c["sink_row"] + c["force_row"]
        return ((exact > 0.5).float() * c["full_row"] * c["q_row"]) > 0.5, hits, scores, thr

    mdev = torch.from_numpy(np.unpackbits(ld("mask.bits.npy"), axis=-1).astype(bool))  # [S,H,nbp,nbg]
    assert mdev.shape == (S, H, nbp, nbg), mdev.shape
    decided = ((g_or > 0.5) | (g_valid < 0.5)).expand(S, H, nbp, nbg)  # the mask word does not depend on the hit
    q_real = (lens > 0)[:, None, :, None]  # real query blocks
    thr_pos = ~decided & q_real
    chk = {}
    for label, qb, kc in (("host_fp32_means", qb32, kc32), ("device_bf16_means", qb_dev, kc_dev)):
        gm, hits, sc, thr = golden(qb, kc)
        mm = gm ^ mdev
        margin = (sc - thr.expand_as(sc)).abs()
        mt = mm & thr_pos
        worst = float(margin[mt].max()) if mt.any() else 0.0
        near = thr_pos & (margin <= worst)
        order = torch.argsort(margin[mt], descending=True)[:12]
        pos = torch.nonzero(mt)[order]
        chk[label] = {
            "words": mm.numel(),
            "mismatch": n(mm),
            "mismatch_where_policy_decides": n(mm & decided),
            "mismatch_at_pad_query_blocks": n(mm & ~decided & ~q_real),
            "threshold_words": n(thr_pos),
            "mismatch_threshold_words": n(mt),
            "mismatch_pct_of_threshold_words": pct(n(mt), n(thr_pos)),
            "device_only": n(mt & mdev),
            "cpu_only": n(mt & gm),
            "margin_abs_max": worst,
            "margin_abs_median": float(margin[mt].median()) if mt.any() else 0.0,
            "mismatch_by_margin": {
                str(lim): {"mismatch": n(mt & (margin <= lim)), "threshold_words": n(thr_pos & (margin <= lim))}
                for lim in (0.005, 0.01, 0.02, 0.05, 0.1)
            },
            "threshold_words_within_max_margin": n(near),
            "of_them_agree": n(near & ~mm),
            "score_abs_mean_threshold_words": float(sc[thr_pos].abs().mean()),
            "score_minus_thr_std_threshold_words": float((sc - thr.expand_as(sc))[thr_pos].std()),
            "hit_rate_threshold_words_cpu_pct": pct(n(hits & thr_pos), n(thr_pos)),
            "hit_rate_threshold_words_device_pct": pct(n(mdev & thr_pos), n(thr_pos)),
            "largest_margin_mismatches": [
                {"shard": int(p[0]), "head": int(p[1]), "q_block": int(p[2]), "k_shard": int(p[3]) // nbp,
                 "k_block": int(p[3]) % nbp, "cpu_score_minus_thr": float((sc - thr.expand_as(sc))[tuple(p)]),
                 "device_word": int(mdev[tuple(p)])}
                for p in pos
            ],
            "policy_mismatch_list": [[int(v) for v in p] for p in torch.nonzero(mm & decided)[:50]],
        }  # fmt: skip
        if label == "host_fp32_means":
            hits_pad32 = hits
        del gm, hits, sc, thr, mm, margin, mt, near
    out["device_mask_check"] = chk

    # --- acceptance reads on the device mask words
    sink_k = dc["sink_cols"][0, 0] > 0.5  # [nbg]
    full_k = dc["full_cols"][0, 0] > 0.5
    pre_q = dc["prefix_rows"][:, :, 0] > 0.5  # [S, nbp]
    qv = lens > 0
    out["device_acceptance"] = {
        "sink_key_not_exact_on_real_query_blocks": n(~mdev[:, :, :, sink_k & full_k] & qv[:, None, :, None]),
        "sink_query_missing_a_full_key_block": n(~mdev[:, :, :, full_k] & pre_q[:, None, :, None]),
        "mask_words_set_on_pad_query_rows_beyond_nb": n(mdev[:, :, nb:]),
        "mask_words_set_on_non_full_key_blocks": n(mdev[:, :, :, ~full_k]),
        "mask_words_set_on_tail_key_block": n(mdev[:, :, :, tail_g]),
        "tail_key_block_in_n_valid_blocks": bool(lens[ts, tb] > 0),
        "n_valid_blocks": c["n_valid_blocks"],
        "pad_query_blocks_inside_nb": n((lens == 0)[:, :nb]),
        "hit_words_on_pad_query_blocks_inside_nb": n(mdev & ~decided & ~q_real),
    }

    # --- real block layout [Q, K, H] for the isolation
    r = torch.arange(n_real)
    s_, b_ = r // nb, r % nb
    g_ = s_ * nbp + b_
    to_real = lambda m: m[s_, :, b_][:, :, g_].permute(0, 2, 1).contiguous()  # noqa: E731  [S,H,nbp,nbg] -> [Q,K,H]
    qb_r = qb32[s_, :, b_]  # [Q,H,D]
    kc_r = kc32[:, g_].permute(1, 0, 2).contiguous()  # [K,H,D]
    rc.NB = n_real
    ones = torch.ones(n_real)

    def hits_of(qb, kc):
        return rc.scores(qb, kc) > rc.threshold(qb, *rc.stats(kc, ones), TAU)[:, None, :]

    hit_us = hits_of(qb_r, kc_r)
    hit_nv = hits_of(qb_r, to_bf16(kc_r))  # NVIDIA stores kc as bf16
    hit_dev_means = hits_of(qb_dev[s_, :, b_], kc_dev[:, g_].permute(1, 0, 2).contiguous())
    lens_r = lens.reshape(S, nbp)[s_, b_]
    band = (r[:, None] - r[None, :]).abs() <= 1
    force_k = (r % nb) == 0
    fullk = lens_r >= B
    prefix = r * B < video_start
    ta_rows = np.concatenate([lay["text_indices"], lay["audio_indices"]])
    ta = torch.zeros(n_real, dtype=torch.bool)
    ta[torch.from_numpy(np.unique(ta_rows // B))] = True
    rows_in = torch.bincount(torch.from_numpy(ta_rows // B), minlength=n_real)
    sink_us = (ta, ta) if sink_mode == "text_audio" else (prefix, prefix)
    sink_nv = (ta, ta) if route == "ref2va" else (prefix, prefix)
    out["sink_sets"] = {
        "ours": sink_mode, "nvidia_preset": "text_audio" if route == "ref2va" else "prefix",
        "prefix_blocks": n(prefix), "text_audio_rows": int(len(np.unique(ta_rows))), "text_audio_blocks": n(ta),
        "text_rows": int(lay["text_indices"].shape[0]), "sound_rows": int(lay["audio_indices"].shape[0]),
        "prefix_not_text_audio_blocks": [int(x) for x in torch.nonzero(prefix & ~ta).flatten()][:: max(1, n(prefix & ~ta) - 1)],
        "prefix_not_text_audio_count": n(prefix & ~ta),
        "text_audio_not_prefix_count": n(ta & ~prefix),
        "text_audio_blocks_partly_other_rows": {int(x): int(rows_in[x]) for x in torch.nonzero(ta & (rows_in < lens_r)).flatten()},
    }  # fmt: skip
    # sanity: the real-layout policy of this script with the padded golden hits gives the tree's mask
    kw = dict(band=band, sink=sink_us, force_k=force_k, full_k=fullk, tail_us=True, force_us=True)
    gold_r = to_real(((hits_pad32.float() + c["band"] + c["sink_row"] + c["force_row"]) > 0.5) & (c["full_row"] * c["q_row"] > 0.5))
    out["sanity"] = {
        "real_layout_policy_vs_build_constants_differ": n(final(to_real(hits_pad32), **kw) ^ gold_r),
        "real_layout_hits_vs_padded_hits_differ": n(hit_us ^ to_real(hits_pad32)),
    }
    del gold_r, hits_pad32
    free = ~band & ~prefix[None, :] & ~prefix[:, None] & ~ta[None, :] & ~ta[:, None] & ~force_k[None, :] & fullk[None, :]
    iso = {}
    for label, hit in (("hits_ours_fp32", hit_us), ("hits_nvidia_bf16_kc", hit_nv)):
        t, base, allnv, d, dall, union = isolate(hit, band, sink_us, sink_nv, force_k, fullk)
        video_q = ~prefix
        t["exact_key_blocks_per_video_query_block"] = {
            "ours": round(float(base[video_q].float().sum(1).mean()), 2),
            "all_nvidia_policies": round(float(allnv[video_q].float().sum(1).mean()), 2),
            "of": n_real,
        }
        iso[label] = t
        if label == "hits_ours_fp32" and route == "ref2va" and sink_mode == "prefix":
            # part C on CPU: ours with the text_audio sink (tail and forced first key as ours), against ours as run
            ctl = final(hit, band=band, sink=(ta, ta), force_k=force_k, full_k=fullk, tail_us=True, force_us=True)
            gone = prefix & ~ta  # the picture-condition blocks
            dq = (base ^ ctl) & gone[:, None, None]
            dk = (base ^ ctl) & ~gone[:, None, None] & gone[None, :, None]
            out["sink_control_cpu"] = {
                "sink_blocks_prefix": n(prefix), "sink_blocks_text_audio": n(ta), "blocks_leaving_the_sink": n(gone),
                "mask_differ": n(base ^ ctl), "share_pct": pct(n(base ^ ctl), base.numel()),
                "only_prefix_sink_keeps": n(base & ~ctl), "only_text_audio_keeps": n(ctl & ~base),
                "from_query_rows_no_longer_dense": n(dq),
                "from_key_blocks_no_longer_forced": n(dk),
                "leaving_key_blocks_kept_anyway_by_hit_or_band_pct": pct(
                    n(ctl[~gone][:, gone]), ctl[~gone][:, gone].numel()),
                "leaving_key_blocks_hit_rate_from_video_queries_pct": pct(
                    n(hit[~prefix][:, gone]), hit[~prefix][:, gone].numel()),
                "leaving_query_blocks_exact_key_blocks_mean": round(float(ctl[gone].float().sum(1).mean()), 2),
                "exact_key_blocks_per_video_query_block": {
                    "prefix_sink": round(float(base[video_q].float().sum(1).mean()), 2),
                    "text_audio_sink": round(float(ctl[video_q].float().sum(1).mean()), 2), "of": n_real},
                "sink_key_not_exact": n(~ctl[:, ta & fullk]),
                "sink_query_missing_a_full_key_block": n(~ctl[ta][:, fullk]),
                "mask_words_on_tail_key_block": n(ctl[:, ~fullk]),
                "forced_first_key_blocks_kept": bool(ctl[:, force_k].all()),
            }  # fmt: skip
            del ctl, dq, dk
        del base, allnv, d, dall, union
    out["isolation"] = iso
    sink_free = dict(band=band, sink=sink_us, force_k=force_k, full_k=fullk)
    out["centroid_rounding"] = {
        "fp32_vs_bf16_key_means_nvidia_way": rounding(hit_us, hit_nv, free, **sink_free),
        "fp32_vs_device_bf16_q_and_k_means": rounding(hit_us, hit_dev_means, free, **sink_free),
    }
    m_us = final(hit_us, tail_us=True, force_us=True, **sink_free)
    m_nv = final(hit_nv, band=band, sink=sink_nv, force_k=force_k, full_k=fullk, tail_us=False, force_us=False)
    m_dev = to_real(mdev)
    out["whole_grid"] = {
        "triples": m_us.numel(),
        "ours_cpu_vs_nvidia_transcription_differ": n(m_us ^ m_nv),
        "agree_pct": pct(m_us.numel() - n(m_us ^ m_nv), m_us.numel()),
        "device_words_vs_nvidia_transcription_differ": n(m_dev ^ m_nv),
        "device_agree_pct": pct(m_us.numel() - n(m_dev ^ m_nv), m_us.numel()),
        "kept_ours_cpu_pct": pct(n(m_us), m_us.numel()),
        "kept_device_pct": pct(n(m_dev), m_us.numel()),
        "kept_nvidia_transcription_pct": pct(n(m_nv), m_us.numel()),
    }
    sc = rc.scores(qb_r, kc_r)
    margin = (sc - rc.threshold(qb_r, *rc.stats(kc_r, ones), TAU)[:, None, :]).abs()
    del sc
    out["composed"] = composed(hit_us, hit_nv, m_us, m_nv, margin, sink_nv=sink_nv, **sink_free)
    return out


# ----------------------------------------------------------------------------- task 1880's fixture (sampled blocks)


def fixture1880(folder, threads):
    torch.set_num_threads(threads)
    rc = route_cmp()
    blocks = [b for b in range(rc.NB) if all(os.path.isfile(os.path.join(folder, x, f"b{b}.bin")) for x in ("kr", "qr"))]
    idx = torch.tensor(blocks)
    q_bar = torch.stack([rc.load(folder, "qr", b).mean(0) for b in blocks])
    kc32 = torch.stack([rc.load(folder, "kr", b).mean(0) for b in blocks])
    video = (idx >= rc.SINK_LAST) & (idx < rc.NB - 1)
    has_last = (rc.NB - 1) in blocks
    w = torch.ones(len(blocks))
    w[video] = (rc.NB - rc.SINK_LAST - (1 if has_last else 0)) / int(video.sum())
    hits_of = lambda kc: rc.scores(q_bar, kc) > rc.threshold(q_bar, *rc.stats(kc, w), TAU)[:, None, :]  # noqa: E731
    hit_us, hit_nv = hits_of(kc32), hits_of(to_bf16(kc32))
    band = (idx[:, None] - idx[None, :]).abs() <= 1
    prefix = idx < rc.SINK_LAST
    force_k = idx % rc.SHARD_BLOCKS == 0
    fullk = idx != rc.NB - 1
    sink = (prefix, prefix)  # text route: NVIDIA's preset keeps the prefix sink, the same blocks as ours
    out = {
        "case": "fixture 1880 (text, forward 1, original block 0, authors' code on CPU; a sample of blocks)",
        "blocks_sampled": len(blocks), "of": rc.NB, "ragged_block_sampled": has_last, "tau": TAU,
        "forced_key_blocks_sampled": [int(b) for b in idx[force_k]],
        "sink_sets": {"ours": "prefix", "nvidia_preset": "prefix", "prefix_blocks": rc.SINK_LAST},
        "isolation": {},
    }  # fmt: skip
    for label, hit in (("hits_ours_fp32", hit_us), ("hits_nvidia_bf16_kc", hit_nv)):
        out["isolation"][label] = isolate(hit, band, sink, sink, force_k, fullk)[0]
    free = ~band & ~prefix[None, :] & ~prefix[:, None] & ~force_k[None, :] & fullk[None, :]
    kw = dict(band=band, sink=sink, force_k=force_k, full_k=fullk)
    out["centroid_rounding"] = {"fp32_vs_bf16_key_means_nvidia_way": rounding(hit_us, hit_nv, free, **kw)}
    m_us = final(hit_us, tail_us=True, force_us=True, **kw)
    m_nv = final(hit_nv, tail_us=False, force_us=False, **kw)
    out["sampled_grid"] = {
        "triples": m_us.numel(),
        "ours_cpu_vs_nvidia_transcription_differ": n(m_us ^ m_nv),
        "agree_pct": pct(m_us.numel() - n(m_us ^ m_nv), m_us.numel()),
    }
    margin = (rc.scores(q_bar, kc32) - rc.threshold(q_bar, *rc.stats(kc32, w), TAU)[:, None, :]).abs()
    out["composed"] = composed(hit_us, hit_nv, m_us, m_nv, margin, sink_nv=sink, **kw)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        res = capture(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), *sys.argv[6:7])
    else:
        res = fixture1880(sys.argv[2], int(sys.argv[3]))
    json.dump(res, sys.stdout, indent=1)
    print()
