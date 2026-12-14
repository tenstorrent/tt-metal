#!/usr/bin/env python3
"""secs1882.py DIR LABEL...: seconds rows of task 1882 from each label's results.jsonl (one record per clip).

Per clip: whole call, per-forward seconds (D dense, S sparse, L low-res), set-up (first forward start), the rest
between forwards, audio + VAE decode, host load, and the checks the driver wrote (blocks without a request on the
sparse forwards, dense flags). Then per label the mean of the arm clips and of the twin clips over the seeds,
with the reconcile line. Writes DIR/secs1882.json and prints short rows.
"""
import json, sys, os, statistics as st
D = sys.argv[1]; out = {}
for lab in sys.argv[2:]:
    p = os.path.join(D, lab, "results.jsonl")
    if not os.path.exists(p): print(lab, "no results.jsonl"); continue
    rows = {}
    for l in open(p):
        r = json.loads(l); rows[r["clip"]] = r  # the last record of a clip wins
    grp = {}
    for c, r in rows.items():
        fs, ft = r["forward_start_t"], r["step_t"]
        fw = [round(b - a, 3) for a, b in zip(fs, ft)]
        flags = r.get("sol_dense_set") or []
        low = bool(r.get("lowres_clip"))
        kind = ["D" if f else "S" for f in flags]
        if low and kind: kind[0] = "L"
        m = r["marks"]
        dec = round(m["vae:end"] - m["vae:start"], 3); aud = round(m["audio:end"] - m["audio:start"], 3)
        setup = round(fs[0], 3); gaps = round(sum(fs[i + 1] - ft[i] for i in range(len(fs) - 1)), 3)
        tail = round(m["denoising:end"] - ft[-1], 3)
        resid = round(r["call_s"] - setup - sum(fw) - gaps - tail - aud - dec - (m["vae:start"] - m["audio:end"]), 3)
        sb = r.get("sol_blocks_set") or []
        sparse_blocks = sorted({tuple(b[1]) for b, f in zip(sb, flags) if not f})
        e = dict(clip=c, seed=r["seed"], warm=bool(r.get("warm_up_clip")), forwards=r["forwards"], kind="".join(kind),
                 call_s=r["call_s"], fw=fw, setup=setup, gaps=gaps, tail=tail, audio=aud, decode=dec, resid=resid,
                 dec_dev=r["decode_profile"]["device"], dec_join=r["decode_profile"]["readback_join"],
                 export_s=r.get("export_s"), load1=round(r["host"]["load1"], 2), padded=r["padded"], rows=r["rows"],
                 grid=r["grid"], lift4=r.get("lift4"), count_lowres=r.get("count_lowres_env"), edge_ok=r.get("edge_ok"),
                 dense_ok=r.get("sol_dense_ok"), sparse_forwards=r.get("sparse_forwards"),
                 no_request_blocks_on_sparse=[list(x) for x in sparse_blocks], sol=r.get("sol_schedule"),
                 lowres_env=r.get("lowres_env"), noise=r["noise_sha256"]["video"], frames_sha=r["frames_sha256"],
                 latent=r.get("latent_sha256"), build=r["build"], commit=r["overlay_commit"], at=r["at"],
                 mode=r["mode"], case=r["case"], dense_steps_env=r.get("dense_steps_env"), edge_last=r.get("edge_last"))
        grp[c] = e
        w = "warm " if e["warm"] else ""
        print(f"{w}{c[len(lab)+1:]:28s} {e['kind']:6s} call {e['call_s']:6.2f}  fw {' '.join('%.2f' % x for x in fw)}  setup {setup:.2f} dec {dec:.2f} load {e['load1']:5.2f} blocks {e['no_request_blocks_on_sparse']} ok {e['edge_ok']}/{e['dense_ok']} noise {e['noise'][:8]}")
    out[lab] = grp
    for name, sel in (("arm", lambda e: "S" in e["kind"]), ("twin", lambda e: "S" not in e["kind"])):
        es = [e for e in grp.values() if sel(e) and not e["warm"]]
        if not es: continue
        mean = lambda k: round(st.mean(e[k] for e in es), 3)
        dn = [x for e in es for x, k in zip(e["fw"], e["kind"]) if k == "D"]; sp = [x for e in es for x, k in zip(e["fw"], e["kind"]) if k == "S"]
        lo = [x for e in es for x, k in zip(e["fw"], e["kind"]) if k == "L"]
        s = dict(n=len(es), call_s=mean("call_s"), call_min=min(e["call_s"] for e in es), call_max=max(e["call_s"] for e in es),
                 dense_fw=round(st.mean(dn), 3) if dn else None, sparse_fw=round(st.mean(sp), 3) if sp else None,
                 lowres_fw=round(st.mean(lo), 3) if lo else None, fw_sum=round(st.mean(sum(e["fw"]) for e in es), 3),
                 setup=mean("setup"), gaps=mean("gaps"), tail=mean("tail"), audio=mean("audio"), decode=mean("decode"),
                 resid=mean("resid"), load1=mean("load1"), export_s=mean("export_s"))
        out[lab + ":" + name] = s
        print(f"  {lab} {name} n={s['n']}: call {s['call_s']} ({s['call_min']}-{s['call_max']}) = setup {s['setup']} + forwards {s['fw_sum']} (D {s['dense_fw']} S {s['sparse_fw']} L {s['lowres_fw']}) + between {s['gaps']} + tail {s['tail']} + audio {s['audio']} + decode {s['decode']} + rest {s['resid']}; load {s['load1']}; export {s['export_s']}")
json.dump(out, open(os.path.join(D, "secs1882.json"), "w"), indent=1)
