"""dense_switches.py: what the records of the served-vs-dense '-d-s44' clips say was switched back and what stayed on.

Reads /home/smarton/fasth3/private/served-vs-dense/clips/index.jsonl (one record a clip, from the job logs) and this
task's own clip record for the start noise and the encoder's dtype. Prints text; CPU only, no device.
"""
import json

SERVED = "/home/smarton/fasth3/private/served-vs-dense/clips/index.jsonl"
OURS = "/home/smarton/fasth3/data/t1151/out/%s/%s.json"
KEYS = ("tree", "job", "pattern_ran", "lowres_forwards", "sol_schedule", "ring_matmul_lofi", "video_shift")


def ours(label, name):
    try:
        r = json.load(open(OURS % (label, name)))
    except OSError:
        return "no record"
    return f"start noise {json.dumps(r.get('noise_sha256'))}, encoder {r.get('vae_encoder_dtype')}, arm switches {json.dumps(r.get('arm_env'))}"


for line in open(SERVED):
    r = json.loads(line)
    if not r["name"].endswith("-d-s44"):
        continue
    print(r["name"])
    print("  " + ", ".join(f"{k} {r.get(k)}" for k in KEYS))
    print("  arm switches: " + json.dumps(r["arm_env"]))
    print("  switched back at load: " + json.dumps(r["load_switched_back"]))
    print("  speed defaults the record lists as still on: " + (json.dumps(r["speed_defaults"]) if r["speed_defaults"] else "none"))
    print("  other load settings: " + json.dumps(r["load_switches_other"]))
    print("  start noise: " + json.dumps(r["noise_sha256"]))
    label = r["name"].split("-")[0]
    print("  this task's default-path clip: " + ours(label, r["name"].replace("-d-s44", "-a-s44")))
