"""t1593: the proof clip's record from yyz2-c21u08 beside its blx04 twin: hashes equal or not, and the seconds rows.
Usage: python3 -I cmp1593.py <box record.json> [<twin record.json>]"""
import json
import statistics
import sys

TWIN = "/home/smarton/fasth3/data/t1526/out/flashon-b21574/flashon-b21574-ex4s-n243-f6-e-s44.json"  # blx04 job 366, the tip itself


def row(name, r):
    m = r["marks"]
    st = r["step_t"]
    fw = statistics.median(b - a for a, b in zip(st, st[1:]))
    return {
        "box": name,
        "tree": r["tree"][:12],
        "job": r.get("job"),
        "first_clip_of_process": r.get("first_clip_of_process"),
        "encoder_s": round(m["encoder:end"] - m["encoder:start"], 2),
        "denoise_s": round(m["denoising:end"] - m["denoising:start"], 2),
        "forward_s": round(fw, 3),
        "vae_s": round(m["vae:end"] - m["vae:start"], 2),
        "call_s": r["call_s"],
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
print("ROW " + json.dumps(row("yyz2-c21u08", box)))
print("ROW " + json.dumps(row("blx04", twin)))
