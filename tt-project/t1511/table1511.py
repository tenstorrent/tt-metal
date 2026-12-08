"""t1511: drive_flash1511t.py records -> fasth3_ab.py's record format, then its table.
usage: table1511.py <out root> <label>... ; a label lzoff* is arm off, lzon* is arm on."""

import ast, json, sys

root, labels = sys.argv[1], sys.argv[2:]
out = root + "/ab-" + "-".join(labels) + ".jsonl"
with open(out, "w") as f:
    for lab in labels:
        for line in open("%s/%s/results.jsonl" % (root, lab)):
            d = json.loads(line)
            m = d["marks"] if isinstance(d["marks"], dict) else ast.literal_eval(d["marks"])
            st = d["step_t"] if isinstance(d["step_t"], list) else json.loads(d["step_t"])
            sec = {k[:-6]: m[k[:-6] + ":end"] - m[k] for k in m if k.endswith(":start")}
            h = d.get("host") or {}
            f.write(
                json.dumps(
                    {
                        "arm": "on" if lab.startswith("lzon") else "off",
                        "block": lab,
                        "seed": d["seed"],
                        "job": d["job"],
                        "kind": "warm" if d.get("warm_up_clip") else "timed",
                        "wall_s": d["call_s"],
                        "sections_s": sec,
                        "step_end_s": [t - m["denoising:start"] for t in st],
                        "k": 0,
                        "clip": d["clip"],
                        "load1": round(h.get("load1", 0), 1),
                        "mem_free_gb": round(h.get("mem_free_mb", 0) / 1024, 1),
                        "sha": str(d.get("frames_sha256"))[:12],
                    }
                )
                + "\n"
            )
print(out)
