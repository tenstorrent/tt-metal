"""compare1823.py <results.jsonl of label t1823-served> <out.json>: task 1823's two clips against the records of task 1801.

The 4-forward clip (key 4, no dense key, the worker's forwards 2-4 sparse) must equal the 4-step dense clip of record,
the 6-forward clip (same worker env) its twin with forwards 2-4 sparse. Exit 0: both equal; 1: a hash differs; 3: a row
is missing.
"""
import json
import sys

REC = "/home/smarton/fasth3/data/flash-4step/out"
PAIRS = {  # this job's clip token: (record file, record clip, the dense flags each forward must have got)
    "st1s-n243-f4-t-s42": ("t1801k2-served", "t1801k2-served-st1s-n243-f4-t-s42-d3", [True] * 4),
    "st1s-n243-f6-t-s42": (
        "t1801t-served",
        "t1801t-served-st1s-n243-f6-t-s42-d2",
        [True, False, False, False, True, True],
    ),
}
# what the 4-forward clip must not be: the record with forwards 2-4 sparse
SPARSE4 = ("t1801t-served", "t1801t-served-st1s-n243-f4-t-s42-d0")


def rows(path):
    return {r["clip"]: r for r in (json.loads(l) for l in open(path) if l.strip()) if "clip" in r}


def main(results, out):
    mine, res, bad = rows(results), {}, 0
    for token, (label, clip, dense) in PAIRS.items():
        m, r = mine.get(f"t1823-served-{token}"), rows(f"{REC}/{label}/results.jsonl").get(clip)
        if m is None or r is None:
            print(f"MISSING {token}: mine {m is not None}, record {r is not None}")
            return 3
        e = {
            "frames_equal": m["frames_sha256"] == r["frames_sha256"],
            "audio_equal": m["audio_sha256"] == r["audio_sha256"],
            "dense_set": m.get("sol_dense_set"),
            "dense_set_ok": m.get("sol_dense_set") == dense,
            "frames_sha256": m["frames_sha256"],
            "audio_sha256": m["audio_sha256"],
            "record": clip,
            "record_frames_sha256": r["frames_sha256"],
            "record_audio_sha256": r["audio_sha256"],
            "call_s": m.get("call_s"),
            "load1": round(m.get("host", {}).get("load1", -1), 1),
            "record_call_s": r.get("call_s"),
            "record_load1": round(r.get("host", {}).get("load1", -1), 1),
        }
        bad += not (e["frames_equal"] and e["audio_equal"] and e["dense_set_ok"])
        res[token] = e
    s = rows(f"{REC}/{SPARSE4[0]}/results.jsonl").get(SPARSE4[1])
    if s is not None:
        res["st1s-n243-f4-t-s42"]["equals_sparse_record"] = (
            res["st1s-n243-f4-t-s42"]["frames_sha256"] == s["frames_sha256"]
        )
    json.dump(res, open(out, "w"), indent=1)
    for token, e in res.items():
        print(
            f"CMP {token}: frames {'equal' if e['frames_equal'] else 'DIFFER'}, audio "
            f"{'equal' if e['audio_equal'] else 'DIFFER'}, dense set {e['dense_set']} "
            f"{'ok' if e['dense_set_ok'] else 'WRONG'}, {e['call_s']} s at load {e['load1']} "
            f"(record {e['record_call_s']} s at load {e['record_load1']})"
        )
    print("COMPARE " + ("EQUAL" if not bad else "DIFF"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
