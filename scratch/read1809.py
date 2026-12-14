"""t1809: print one line a clip from results.jsonl of the given arms. Usage: read1809.py <tree folder> <arm>..."""
import json, os, sys

root = f"/home/smarton/fasth3/data/flash-ref-overhead/out/{sys.argv[1]}"
for arm in sys.argv[2:]:
    p = f"{root}/{arm}/results.jsonl"
    if not os.path.exists(p):
        print(arm, "no results")
        continue
    for line in open(p):
        r = json.loads(line)
        se = r.get("step_end_s") or []
        steps = [round(se[i] - se[i - 1], 3) for i in range(1, len(se))]
        sec = {k: round(v, 2) for k, v in (r.get("sections_s") or {}).items() if not k.startswith("denoising_step")}
        ag = {
            n: (
                a.get("same"),
                a.get("psnr_y") and round(a["psnr_y"], 2),
                round(a.get("mean", 0), 2),
                (a.get("sound") or {}).get("same"),
                (a.get("sound") or {}).get("cos") and round(a["sound"]["cos"], 3),
            )
            for n, a in (r.get("against") or {}).items()
        }
        print(
            arm,
            r.get("kind"),
            r.get("seed"),
            "wall",
            round(r.get("wall_s", 0), 2),
            "seq",
            r.get("seq"),
            "first",
            se and round(se[0], 2),
            "steps",
            steps,
            sec,
            ag,
            "rms",
            (r.get("sound") or {}).get("rms_db"),
        )
