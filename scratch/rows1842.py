"""Print the timed rows of the t1842 jobs: python3 rows1842.py <tree> <arm>..."""
import json, sys

root = "/home/smarton/fasth3/data/flash-ref-overhead/out/"
tree, arms = sys.argv[1], sys.argv[2:]
for arm in arms:
    rows = [json.loads(l) for l in open(f"{root}{tree}/{arm}/results.jsonl")]
    for x in rows:
        if x.get("kind") != "timed":
            continue
        se = x["step_end_s"]
        steady = (se[-1] - se[0]) / (len(se) - 1)
        setup = se[0] - steady
        ag = x.get("against") or {}
        agc = {
            k: (
                {
                    kk: (round(vv, 3) if isinstance(vv, float) else vv)
                    for kk, vv in v.items()
                    if kk in ("same", "psnr_y", "psnr", "pcc", "sound_cos", "audio_cos")
                }
                if isinstance(v, dict)
                else v
            )
            for k, v in ag.items()
        }
        snd = x.get("sound")
        print(
            arm,
            x["job"],
            "seed",
            x["seed"],
            "wall",
            x["wall_s"],
            "fwd",
            round(steady, 3),
            "setup",
            round(setup, 3),
            "aiclk",
            x.get("aiclk"),
            "load1",
            x.get("load1"),
            "seq",
            x.get("seq"),
            "sha",
            str(x.get("sha"))[:12],
            "against",
            json.dumps(agc)[:400],
            "sound",
            json.dumps(snd)[:200],
        )
