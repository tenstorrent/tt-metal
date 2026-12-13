#!/usr/bin/env python3
"""records1745.py: one line per TT Console clip of task 1745 from its record.json (request, seed, size, frames, fps,
the service's own times and the file's sha256). The seconds are another deployment's delivery time, not device seconds."""
import datetime, glob, json, os, sys

D = "/home/smarton/fasth3/data/console-lines"


def ts(s):
    return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if isinstance(s, str) else None


rows = []
for p in sorted(glob.glob(D + "/clips/ttc-lx-*/record.json")):
    r = json.load(open(p))
    f = r.get("final_answer") or {}
    st = (r.get("ffprobe") or {}).get("streams", [{}])[0]
    c, s, e = ts(f.get("created_at")), ts(f.get("started_at")), ts(f.get("completed_at"))
    rows.append({
        "clip": r["clip"], "mode": r["mode"], "scene": r["scene"], "seed": r["seed"], "repeat": r["repeat"], "model": r.get("model"),
        "picture_sent_as": r.get("picture_sent_as"), "size": "%sx%s" % (st.get("width"), st.get("height")),
        "frames": st.get("nb_read_frames"), "fps": st.get("r_frame_rate"), "codec": st.get("codec_name"), "pix_fmt": st.get("pix_fmt"),
        "duration_s": ((r.get("ffprobe") or {}).get("format") or {}).get("duration"), "bytes": r.get("bytes"), "sha256": r.get("sha256"),
        "service_queue_s": round(s - c, 1) if c and s else None, "service_run_s": round(e - s, 1) if s and e else None,
        "service_created_to_completed_s": round(e - c, 1) if c and e else None,
        "our_wall_submit_to_final_s": r.get("wall_submit_to_final_s"), "resolution_said": f.get("resolution"),
        "duration_said_s": f.get("duration_seconds"), "seed_in_answer": f.get("seed"),
    })  # fmt: skip
json.dump(rows, open(D + "/measures/console-records.json", "w"), indent=1)
for r in rows:
    print(r["clip"][7:], r["size"], r["frames"], r["fps"], r["bytes"], (r["sha256"] or "")[:12], "queue", r["service_queue_s"], "run", r["service_run_s"],
          "created-to-completed", r["service_created_to_completed_s"], "our wall", r["our_wall_submit_to_final_s"])  # fmt: skip
