"""tt-project/t1893/read1893.py <results.jsonl>: one short line per clip of a task 1893 job, from the kit's fresh_rows.split."""
import json
import sys

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/harness/templates/broker-box")
import fresh_rows as fr  # noqa: E402

rows = [json.loads(line) for line in open(sys.argv[1])]
names = None
for r in rows:
    if "step_end_s" not in r:
        print("row without clip:", json.dumps(r)[:200])
        continue
    pre1, st = fr.split(r)
    names = names or list(st)
    fwd = r["step_end_s"][-1] - pre1
    sec = r.get("sections_s", {})
    n = len(r["step_end_s"])
    between = round(r["fwd_start_s"][4] - r["step_end_s"][3], 3) if n > 4 else None
    post = round(sum(v[0] for v in r["marks_all"].values()) - sum(v[0] for v in r["marks_pre"].values()), 3)
    rest = r["wall_s"] - pre1 - fwd - sec.get("audio", 0) - sec.get("vae", 0)
    per = [round(r["step_end_s"][i] - r["fwd_start_s"][i], 3) for i in range(n)]
    print(
        f'{r["n"]:>2} {r["tag"]:<13} set {r["set"]:<4} seed {r["seed"]} clip {r["wall_s"]:.2f} pre {pre1:.3f} '
        f'{[round(st[k], 3) for k in names]} fwd {fwd:.2f} {per} between {between} post-marks {post} '
        f'aud {sec.get("audio", 0):.2f} vae {sec.get("vae", 0):.2f} rest {rest:.2f} tok {r["tokens"]} seq {r["seq"]} '
        f'newseq {r["new_seq"]} rung {r["new_rung"]} load {r["load1"]}/{r["load1_end"]} sync {r["sync"]}'
    )
print("stages:", names)
