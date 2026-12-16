"""Gate of task 1972's device job: byte-equality against task 1965's job a2, the device-step log line per arm,
the neighbouring cell against the base tree. Prints one line per check and exits 1 on a miss."""
import json
import sys

mine, ref, nb_base = sys.argv[1:4]


def rows(path):
    return [json.loads(line) for line in open(path)]


def clips(path):
    return [r for r in rows(path) if r.get("row") == "clip"]


bad = 0
all_rows = rows(mine)
cut = [r["row"] for r in all_rows if r.get("row") not in ("load", "clip", "done")]
print(f"rows other than load/clip/done: {cut or 'none'}")
bad += bool(cut)
ours = {(r["arm"], r.get("round"), r["kind"], r["seed"], r["shift"]): r for r in clips(mine)}
theirs = {(r["arm"], r.get("round"), r["kind"], r["seed"], r["shift"]): r for r in clips(ref)}
for arm in ("on", "off"):
    keys = [k for k in ours if k[0] == arm]
    same = [
        k
        for k in keys
        if k in theirs and (ours[k]["sha"], ours[k]["audio_sha"]) == (theirs[k]["sha"], theirs[k]["audio_sha"])
    ]
    timed = [k for k in keys if k[2] == "timed"]
    timed_same = [k for k in timed if k in same]
    stepped = [k for k in keys if "stepped on the device" in json.dumps(ours[k].get("log", ""))]
    want = len(keys) if arm == "on" else 0
    print(
        f"arm {arm}: {len(same)} of {len(keys)} clips byte-equal to 1965 a2's {arm} clips (picture and sound), "
        f"timed {len(timed_same)} of {len(timed)}; device-step log line on {len(stepped)} of {len(keys)} (want {want})"
    )
    bad += len(same) != len(keys) or len(stepped) != want
    for k in keys:
        if k not in same:
            print("  differs:", k, ours[k]["sha"][:10], theirs.get(k, {}).get("sha", "none")[:10])
nb = [r for r in clips(mine) if r["arm"] == "nb"]
base = clips(nb_base)
ok = len(nb) == 1 and len(base) == 1 and (nb[0]["sha"], nb[0]["audio_sha"]) == (base[0]["sha"], base[0]["audio_sha"])
stepped = sum("stepped on the device" in json.dumps(r.get("log", "")) for r in nb)
print(
    f"neighbour (6 s, {nb[0].get('frames') if nb else '?'} frames, key unset): head {nb[0]['sha'][:10] if nb else 'none'} / base "
    f"{base[0]['sha'][:10] if base else 'none'}, sound {nb[0]['audio_sha'][:10] if nb else 'none'} / "
    f"{base[0]['audio_sha'][:10] if base else 'none'}: {'byte-equal' if ok else 'DIFFERS'}; device-step log line on {stepped} (want 0)"
)
bad += (not ok) or stepped != 0
sys.exit(1 if bad else 0)
