#!/usr/bin/env python3
"""FastH3 task 1594: the texts of the yyz2-d26u08 proof clip, made from ROWS.txt (written by chain1594.sh).

  finish1594.py proof <ROWS.txt> <proof record json> <blx04 record of the same tree> <out dir>
      writes PROOF.txt (the proof lines of the READY marker), ROWSNOTE.txt (the ROWS note) and PROOF.json in <out dir>;
      prints SECONDS_OK or SECONDS_AGAIN; fails when a byte row differs from the blx04 twin.
  finish1594.py result <out dir> <READY.txt> <result json to write>
      writes the task's hand-off (status done) from PROOF.json and the READY text.
"""
import json
import sys

KEYS = ("noise_sha256", "latent_sha256", "frames_sha256", "audio_sha256")
GH = "https://github.com/tenstorrent/tt-metal"
TIP = "ba296b215de653fbed0076d0a75e3e1915e176db"
TASK = "[task #1594](%s/tree/fasth3-opt/tt-project/t1594)" % GH
LANE = "/home/smarton/fasth3-d26u08"


def split(r):
    """Seconds of one clip record: the call, one forward, the stages, the host's 1-minute load."""
    m, st = r.get("marks") or {}, r.get("step_t") or []

    def d(k):
        return round(m[k + ":end"] - m[k + ":start"], 2) if k + ":end" in m and k + ":start" in m else None

    return {"call": r.get("call_s"), "forward": round((st[-1] - st[0]) / (len(st) - 1), 2) if len(st) > 1 else None,
            "encoder": d("encoder"), "denoise": d("denoising"), "decode": d("vae"),
            "load": (r.get("host") or {}).get("load1"), "first_of_kind": bool(r.get("first_of_kind_in_process"))}


def proof(rows_path, rec_path, tip_path, out):
    rows = [json.loads(line) for line in open(rows_path) if line.startswith("{")]
    twin, row = rows[0], rows[1]
    assert all(row["equal_to_twin"].values()), row["equal_to_twin"]
    rec, tip = json.load(open(rec_path)), json.load(open(tip_path))
    assert rec.get("forwards") == 6 and rec.get("seed") == 44 and rec.get("model") == "flash", "not the proof request"
    same_tree = tip.get("tree") == rec.get("tree") and all(rec.get(k) == tip.get(k) for k in KEYS)
    s, b = split(rec), split(tip)
    ok = s["load"] is not None and s["load"] <= 16 and s["call"] is not None
    twins = "blx04 job %s (tree %s)" % (twin["job"], twin["tree"][:12])
    if same_tree:
        twins += " and blx04 job %s on the same tree %s" % (tip["job"], tip["tree"][:12])
    head = ("Flash 10 s 1344x768 first + last frame (hedgehog ex4), seed 44, 6 forwards, as served: job %s on yyz2-d26u08, "
            "tree %s." % (rec["job"], rec["tree"][:12]))
    byt = ("bytes: noise, latent (%s), frames (sha256 %s) and audio (sha256 %s) are equal to blx04's clip of the same "
           "request and seed: %s." % (rec["latent_sha256"][:16], rec["frames_sha256"][:16], rec["audio_sha256"][:16], twins))
    if ok:
        sec = ("seconds on yyz2-d26u08, this box's own row (seconds across boxes are relative): %.2f s a clip, %.2f s a "
               "forward, text encoder %.2f s, denoise %.2f s, decode %.2f s, at a 1-minute host load of %.1f%s."
               % (s["call"], s["forward"], s["encoder"], s["denoise"], s["decode"], s["load"],
                  " (first clip of its kind in its process)" if s["first_of_kind"] else ""))
        sec2 = ("blx04 beside it, job %s on tree %s: %.2f s a clip, %.2f s a forward, text encoder %.2f s, denoise %.2f s, "
                "decode %.2f s, at a 1-minute host load of %.1f (a loaded host%s)."
                % (tip["job"], tip["tree"][:12], b["call"], b["forward"], b["encoder"], b["denoise"], b["decode"], b["load"],
                   "; first clip of its kind in its process" if b["first_of_kind"] else ""))
    else:
        sec = ("no seconds row from this clip: the box's 1-minute load was %s (over 16 or unread), so the row is to be "
               "taken again." % ("%.1f" % s["load"] if s["load"] is not None else "not read"))
        sec2 = ""
    lines = [head, byt, sec] + ([sec2] if sec2 else [])
    open(out + "/PROOF.txt", "w").write("\n".join(lines) + "\n")
    open(out + "/ROWSNOTE.txt", "w").write(
        "ROWS: yyz2-d26u08 proof clip (task #1594). " + head + " " + byt[0].upper() + byt[1:] + " "
        + sec[0].upper() + sec[1:] + (" " + sec2[0].upper() + sec2[1:] if sec2 else "") + "\n")
    json.dump({"job": rec["job"], "tree": rec["tree"], "frames_sha256": rec["frames_sha256"], "twin_job": twin["job"],
               "twin_tree": twin["tree"], "tip_job": tip["job"], "same_tree_twin": same_tree, "seconds_ok": ok,
               "box": s, "blx04": b, "lines": lines}, open(out + "/PROOF.json", "w"), indent=1)
    print("SECONDS_OK" if ok else "SECONDS_AGAIN", json.dumps(s))


def result(out, ready_path, dest):
    p = json.load(open(out + "/PROOF.json"))
    assert p["seconds_ok"], "the seconds row is to be taken again: a worker writes this hand-off"
    ready = open(ready_path).read().rstrip("\n")
    s, b = p["box"], p["blx04"]
    when = ready.split("written ", 1)[1].split(" by ", 1)[0]
    tip = "[%s](%s/commit/%s)" % (TIP[:12], GH, TIP)
    twins = "blx04 job %s (tree [%s](%s/commit/%s))" % (p["twin_job"], p["twin_tree"][:12], GH, p["twin_tree"])
    if p["same_tree_twin"]:
        twins += " and blx04 job %s on the same tree" % p["tip_job"]
    conclusion = ("yyz2-d26u08 renders the proof clip like blx04: noise, latent, frames and audio are byte-equal. "
                  "Warm seconds there: %.2f s a clip and %.2f s a forward at a 1-minute host load of %.1f "
                  "(blx04 job %s: %.2f s a clip and %.2f s a forward at load %.1f; seconds across boxes are relative). "
                  "It is READY since %s." % (s["call"], s["forward"], s["load"], p["tip_job"], b["call"], b["forward"],
                                             b["load"], when))
    message = "\n".join([
        "yyz2-d26u08 is READY as a FastH3 device lane since %s: its proof clip has the same bytes as blx04's (%s)."
        % (when, TASK),
        "- Proof clip: Flash 10 s 1344x768, first + last frame, hedgehog ex4, seed 44, 6 forwards, as served; job %s on "
        "yyz2-d26u08, ltx-rt %s. Noise, latent, frames (sha256 %s) and audio are byte-equal to %s."
        % (p["job"], tip, p["frames_sha256"][:16], twins),
        "- Seconds (relative across boxes): yyz2-d26u08 %.2f s a clip, %.2f s a forward, text encoder %.2f s, denoise "
        "%.2f s, decode %.2f s, at a 1-minute host load of %.1f. blx04 job %s: %.2f s a clip, %.2f s a forward, at a "
        "host load of %.1f."
        % (s["call"], s["forward"], s["encoder"], s["denoise"], s["decode"], s["load"], p["tip_job"], b["call"],
           b["forward"], b["load"]),
        "- State read: 31 chips at 00:42 EST, 32 on PCI at 00:47 EST. Quad's run ended at 00:44 EST with a failed reset; "
        "after it the firmware answered on 1 of 32 chips (01:17 to 01:51 EST), and our first job at 01:08 EST could not "
        "open the device (`Query mappings failed on device 0 (0000:01:00.0): No such device`). All 32 chips answered "
        "from 01:55 EST, and the cache build and the proof clip ran after that. We reset nothing and wrote to no chip.",
        "- Quad was told three times: at 00:54 EST that FastH3 uses the box only under the lock `yyz2-d26u08`, with "
        "the ask to take the same lock (note 492f901c49c11f4c; it named the chip reads' times wrong, they were 00:42 "
        "and 00:47 EST); at 01:45 EST that the firmware answered on 1 of 32 chips, with the ask for the reset (note "
        "7d53b988608995ed); and at 02:12 EST that all 32 answer again, the reset ask is dropped and our jobs run "
        "under the lock (note 4c959d09eefb09c3).",
        "- First job on the lane: task #1561's checks, if it has not found another lane. This task ran no blx04 or "
        "exabox device job.",
        "- The READY text, as written to %s/READY on the box (weights table, caches, command line, rules, proof):"
        % LANE,
        "```", ready, "```"])
    res = {
        "status": "done",
        "summary": ("yyz2-d26u08 is a READY FastH3 device lane since %s (lane folder %s, marker %s/READY, lock "
                    "yyz2-d26u08). ltx-rt ba296b215de6 is built on the box; Flash 9, base H3 45, transformer 16 and "
                    "adapter 2 files are sha256-equal to blx04's lists; the Flash leaves are built. Proof clip job %s: "
                    "noise, latent, frames and audio byte-equal to blx04 job %s%s. %.2f s a clip and %.2f s a forward "
                    "at host load %.1f (blx04 job %s: %.2f s and %.2f s at load %.1f; relative across boxes). "
                    "conclusion: %s"
                    % (when, LANE, LANE, p["job"], p["twin_job"],
                       " and job %s on the same tree" % p["tip_job"] if p["same_tree_twin"] else "", s["call"],
                       s["forward"], s["load"], p["tip_job"], b["call"], b["forward"], b["load"], conclusion)),
        "conclusion": conclusion,
        "message": message,
        "cells": ["state", "setup", "proof-clip", "ready"],
        "outcome": "kept",
        "no_push": "set-up scripts and notes only, all under tt-project/t1594/; no code change for ltx-rt",
        "artifacts": [LANE + "/READY on yyz2-d26u08 (machine ledger entry 8475)",
                      GH + "/tree/fasth3-opt/tt-project/t1594", out + "/ROWS.txt", out + "/READY.txt",
                      "Quad notes 492f901c49c11f4c, 7d53b988608995ed and 4c959d09eefb09c3"],
        "metrics": {"proof_bytes_equal_blx04": True, "box_call_s": s["call"], "box_forward_s": s["forward"],
                    "box_load1": s["load"], "blx04_call_s": b["call"], "blx04_forward_s": b["forward"],
                    "blx04_load1": b["load"], "chips_answering": 32},
        "tried": [{"title": "chip read that counts chips whose firmware answers, as the gate before any device job",
                   "outcome": "kept", "result": "1 of 32 from 01:17 to 01:51 EST, 32 of 32 from 01:55 EST"},
                  {"title": "follower that writes READY the moment the chain ends with equal bytes, no model run",
                   "outcome": "kept", "result": "READY written %s" % when}],
        "context_gaps": ["The box has no /mnt/raid, so the lane is %s on the root disk." % LANE],
    }
    json.dump(res, open(dest, "w"), indent=1)
    print("RESULT_OK", dest)


if __name__ == "__main__":
    {"proof": proof, "result": result}[sys.argv[1]](*sys.argv[2:])
