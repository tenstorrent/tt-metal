"""t1598: the proof clip's record from f202 beside its blx04 twin: hashes equal or not, and the seconds rows with the
stage split (per-forward x forwards + set-up + stages = the call, the residue named).
Usage: python3 -I cmp1598.py <box record.json> [<twin record.json>]"""
import json
import statistics
import sys

TWIN = "/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-ex4s-n243-f6-e-s44.json"  # blx04 job 366, the tip itself


def row(name, r):
    m = r["marks"]
    st = r["step_t"]
    fw = statistics.median(b - a for a, b in zip(st, st[1:]))
    d = lambda k: (m[k + ":end"] - m[k + ":start"]) if k + ":end" in m and k + ":start" in m else 0.0
    den = d("denoising")
    parts = d("encoder") + d("vae_encode") + den + d("audio") + d("vae")
    return {
        "box": name,
        "tree": r["tree"][:12],
        "job": r.get("job"),
        "first_clip_of_process": r.get("first_clip_of_process"),
        "encoder_s": round(d("encoder"), 2),
        "vae_encode_s": round(d("vae_encode"), 2),
        "denoise_s": round(den, 2),
        "forwards": len(st),
        "forward_s": round(fw, 3),
        "setup_s": round(den - fw * len(st), 2),  # denoise minus forwards x the steady forward: the first step's set-up
        "audio_s": round(d("audio"), 2),
        "vae_s": round(d("vae"), 2),
        "call_s": r["call_s"],
        "residue_s": round(r["call_s"] - parts, 2),  # the call minus the five stages: host time between them
        "load1": round(r["host"]["load1"], 1),
    }


box = json.load(open(sys.argv[1]))
twin = json.load(open(sys.argv[2] if len(sys.argv) > 2 else TWIN))
same = {}
for k in ("latent_sha256", "frames_sha256", "audio_sha256"):
    same[k] = box.get(k) == twin.get(k)
same["noise.video"] = box["noise_sha256"]["video"] == twin["noise_sha256"]["video"]
same["noise.audio"] = box["noise_sha256"]["audio"] == twin["noise_sha256"]["audio"]
for k in ("seed", "forwards", "grid", "request", "model", "dynamic_length", "frames_shape", "decode_geometry", "bucket"):
    if box.get(k) != twin.get(k):
        same["request." + k] = False
print("CMP " + json.dumps({"equal": same, "box_latent": box.get("latent_sha256"), "box_frames": (box.get("frames_sha256") or "")[:16]}))
print("ROW " + json.dumps(row("f202", box)))
print("ROW " + json.dumps(row("blx04", twin)))
print(("BYTES_EQUAL " if all(same.values()) else "BYTES_DIFFER ") + ",".join(k for k, v in same.items() if not v))
