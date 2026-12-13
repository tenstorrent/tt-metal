"""rows1717b.py <results.jsonl>: the padding arms' table (task 1717 part B). One line a clip, then the timed means an arm
and flq against flp per seed. Reads only the rows file."""
import json
import sys
from collections import defaultdict


def _steps(v):
    v = list(v.values()) if isinstance(v, dict) else list(v or [])
    v = [float(x) for x in v if isinstance(x, (int, float))]
    return v


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    print(
        "clip\tarm\tseed\twarm\tlogical\tpadded\ttotal_s\tfirst_step_s\tsteady_step_s\texport_s\tuntracked_s\tload_1m\tnoise\tsections"
    )
    timed = defaultdict(dict)
    for r in rows:
        st = _steps(r.get("steps_s"))
        seq = r.get("seq_len") or {}
        sec = r.get("sections") or {}
        secs = " ".join(
            f"{k}={v:.2f}" for k, v in sorted(sec.items(), key=lambda kv: -kv[1]) if isinstance(v, (int, float))
        )
        host = r.get("host") or {}
        print(
            "\t".join(
                str(x)
                for x in (
                    r.get("name") or r.get("token"),
                    r.get("arm"),
                    r.get("seed"),
                    "w" if r.get("warm_up") else "",
                    seq.get("logical"),
                    seq.get("padded"),
                    r.get("total_s"),
                    round(st[0], 3) if st else "",
                    round(sum(st[1:]) / len(st[1:]), 3) if len(st) > 1 else "",
                    r.get("export_s"),
                    r.get("untracked_s"),
                    host.get("load_1m", r.get("load_1m", "")),
                    str(r.get("noise_sha256"))[:12],
                    secs,
                )
            )
        )
        if not r.get("warm_up") and "total_s" in r:
            timed[r.get("arm")][r.get("seed")] = r
    print()
    for arm, by in sorted(timed.items()):
        t = [x["total_s"] for x in by.values()]
        print(f"MEAN {arm}: {sum(t) / len(t):.3f} s over seeds {sorted(by)} (timed clips only)")
    for seed in sorted(set(timed.get("flp", {})) & set(timed.get("flq", {}))):
        a, b = timed["flp"][seed], timed["flq"][seed]
        same = a.get("noise_sha256") == b.get("noise_sha256") and a.get("noise_sha256") is not None
        print(
            f"PAIR seed {seed}: flq - flp = {b['total_s'] - a['total_s']:+.3f} s a clip; same noise: {same}; rule line 2 needs -0.300 or less"
        )
    for seed in sorted(set(timed.get("fl", {})) & set(timed.get("tx", {}))):
        print(
            f"FL-TX seed {seed}: fl - tx = {timed['fl'][seed]['total_s'] - timed['tx'][seed]['total_s']:+.3f} s a clip"
        )


if __name__ == "__main__":
    main(sys.argv[1])
