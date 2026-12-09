#!/usr/bin/env python3
# read1623.py <arm O label> <fp32 label>: seconds per clip with the stage split, host load, noise check and the fp32
# state of each record, as a markdown table (stdout) and seconds-<fp32 label>.json. Reads only the clip records.
import json, sys
C = "/home/smarton/fasth3/data/t1623/clips"
arms = sys.argv[1:3]
out, rows = {}, []
for a in arms:
    for s in (42, 43, 45):
        r = json.load(open(f"{C}/{a}/{a}-ex4s-n243-f6-a-s{s}.json"))
        m, st = r["marks"], r["step_t"]
        fw = [st[i] - st[i - 1] for i in range(1, len(st))]
        per = sum(fw) / len(fw)
        den = m["denoising:end"] - m["denoising:start"]
        setup = (st[0] - m["denoising:start"]) - per
        tail = m["denoising:end"] - st[-1]
        enc = m["encoder:end"] - m["encoder:start"]
        venc = m["vae_encode:end"] - m["vae_encode:start"]
        aud = m["audio:end"] - m["audio:start"]
        vae = m["vae:end"] - m["vae:start"]
        parts = per * len(st) + setup + tail + enc + venc + aud + vae
        out[(a, s)] = d = dict(arm=a, seed=s, call_s=r["call_s"], per_forward_s=round(per, 3), forwards=len(st), setup_s=round(setup, 3),
            denoise_s=round(den, 3), encoder_s=round(enc, 3), vae_encode_s=round(venc, 3), audio_s=round(aud, 3), vae_decode_s=round(vae, 3),
            residue_s=round(r["call_s"] - parts, 3), export_s=r.get("export_s"), load1=round(r["host"]["load1"], 1), job=r.get("job"),
            noise=r["noise_sha256"]["video"][:12], first=r["first_clip_of_process"], warm=r["warm_up_clip"], t1623=r.get("t1623"))
        rows.append(d)
print("| arm | seed | clip s | per forward s | x6 | set-up s | text enc s | picture enc s | audio s | decode s | residue s | export s | load (1 min) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for d in rows:
    print(f"| {d['arm']} | {d['seed']} | {d['call_s']:.2f} | {d['per_forward_s']:.3f} | {d['per_forward_s']*6:.2f} | {d['setup_s']:.2f} | {d['encoder_s']:.2f} | {d['vae_encode_s']:.2f} | {d['audio_s']:.2f} | {d['vae_decode_s']:.2f} | {d['residue_s']:.2f} | {d['export_s']} | {d['load1']} |")
for a in arms:
    v = [out[(a, s)] for s in (42, 43, 45)]
    print(f"mean {a}: clip {sum(x['call_s'] for x in v)/3:.2f} s, per forward {sum(x['per_forward_s'] for x in v)/3:.3f} s, decode {sum(x['vae_decode_s'] for x in v)/3:.2f} s")
for s in (42, 43, 45):
    print(f"seed {s}: same noise {out[(arms[0], s)]['noise'] == out[(arms[1], s)]['noise']} ({out[(arms[0], s)]['noise']})")
t = out[(arms[1], 45)]["t1623"]
print("fp32 state (last clip):", json.dumps({k: t[k] for k in t if k != "refused"}), "refused:", json.dumps(t.get("refused"))[:600])
json.dump(rows, open(f"/home/smarton/fasth3/tt-metal/tt-project/t1623/seconds-{arms[1]}.json", "w"), indent=1)
