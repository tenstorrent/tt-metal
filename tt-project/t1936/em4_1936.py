#!/usr/bin/env python3
# Task 1936, order o948 / message id 6358 (14:45 PST 12-15): the exported arm clips of the Momo seeds 42-44 go to
# /home/smarton/relayer-momo/em4 on the project host, one file per arm, seed and box, with a README modelled on em2's,
# so that the owner's agent measures and looks at them while later arms run. The order lifts the read-only rule for that
# one new folder only: this script creates em4 and writes only inside it. No credentials, tokens or prompts in the README.
# Sources (all on the project host; the box clips came by the chains' rsync, yyz2-c21u08's by ttp copy rsync):
#   om-f3-gbh02   <D>/f302/out/t1936*/<arm>-s<seed>-k25.mp4   (exported on the box by post1936.py)
#   yyz2-c21u08   <D>/c21/out/c21*/<arm>-s<seed>-k25.mp4      (the same)
#   blx04         <D>/clips/<arm>-s<seed>-k25.mp4             (exported on the host by export1936.py from the job's frames)
# Run again after each job: new clips are added, README.txt is written anew. Prints "EM4 new <n> total <n>: <names>".
import glob, hashlib, json, os, re, shutil, sys, time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

D = "/home/smarton/fasth3/data/t1936"
K = os.path.dirname(os.path.abspath(__file__))
EM = os.environ.get("EM4_DIR", "/home/smarton/relayer-momo/em4")
PST = ZoneInfo("America/Los_Angeles")
TREES = {"om-f3-gbh02": "ba296b215de6 (build f1d42f712847)", "yyz2-c21u08": "ba296b215de6 (build f1d42f712847)",
         "blx04": "c43101b15110"}
EXPORT = {"om-f3-gbh02": "on the box, in the job (post1936.py)", "yyz2-c21u08": "on the box, in the job (post1936.py)",
          "blx04": "on the project host from the job's frames (export1936.py)"}


def pst(ts):
    return datetime.fromtimestamp(ts, PST).strftime("%H:%M:%S PST")


def at(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def rows(path):
    out = []
    try:
        for l in open(path):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def blx04_jobs():  # (start, end, id) of the blx04 chain's broker jobs, from its log (UTC stamps)
    jobs, open_ = [], {}
    for l in open(D + "/chain.log", errors="replace") if os.path.exists(D + "/chain.log") else []:
        m = re.match(r"\[chain\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \S+ (submitted job|job) (\d+)( ended)?", l)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        if m.group(2) == "submitted job":
            open_[m.group(3)] = t
        elif m.group(4) and m.group(3) in open_:
            jobs.append((open_.pop(m.group(3)), t, m.group(3)))
    jobs += [(t, 9e18, j) for j, t in open_.items()]
    return jobs


def kit_id(tag):  # the broker's id of a kit job, where its state file is at hand
    for p in (K + "/broker/%s.job.last" % tag, K + "/broker/%s.job" % tag):
        try:
            return open(p).read().split()[0]
        except (OSError, IndexError):
            pass
    return None


# A load-time arm has a job, an env file and a folder of its own, and its clips there are named base-*: the folder's
# label (after t1936 on om-f3-gbh02, after c21 on yyz2-c21u08) names the arm. so-vae64, so-hifi4 and so-accurate are
# the three parts of speed-off, each alone (order of 15:22 PST 12-15).
PARTS = {"so": ("speed-off", "t1936so.env"), "sov": ("so-vae64", "t1936sov.env"), "soh": ("so-hifi4", "t1936soh.env"),
         "soa": ("so-accurate", "t1936soa.env")}
PART_ENV = dict(PARTS.values())


def part(label):
    for pre in ("t1936", "c21"):
        if label.startswith(pre):
            return PARTS.get(label[len(pre):])
    return None


def so_keys(envfile="t1936so.env"):  # what a load-time arm's env file changes against the served one (key=value lines, no paths)
    def kv(p):
        d = {}
        for l in open(p):
            l = l.strip()
            if re.match(r"[A-Z][A-Z0-9_]*=", l) and "/" not in l.split("=", 1)[1]:
                d[l.split("=", 1)[0]] = l.split("=", 1)[1]
        return d
    try:
        a, b = kv(K + "/box/t1936.env"), kv(K + "/box/" + envfile)
    except OSError:
        return "the keys of box/" + envfile
    ch = ["%s=%s (base: %s)" % (k, v, a.get(k, "unset")) for k, v in sorted(b.items()) if a.get(k) != v]
    ch += ["%s unset (base: %s)" % (k, v) for k, v in sorted(a.items()) if k not in b]
    return ", ".join(ch) or "none found"


def sources():
    src = []
    for d in sorted(glob.glob(D + "/f302/out/t1936*")):
        if not os.path.islink(d):
            src.append(("om-f3-gbh02", d, d + "/rows.jsonl", part(os.path.basename(d))))
    for d in sorted(glob.glob(D + "/c21/out/c21*")):
        src.append(("yyz2-c21u08", d, d + "/rows.jsonl", part(os.path.basename(d))))
    src.append(("blx04", D + "/clips", D + "/out/arms/rows.jsonl", None))
    return src


def main():
    now = time.time()
    clips, bj = [], blx04_jobs()
    for box, d, rj, so in sources():
        rr = [r for r in rows(rj) if r.get("kind") == "clip"]
        so_rows = [r for r in rows(D + "/out/speedoff/rows.jsonl") if r.get("kind") == "clip"] if box == "blx04" else []
        base_env = next((r.get("env", {}) for r in rr if r.get("arm") == "base"), {})
        for f in sorted(glob.glob(d + "/*-s4[234]-k25.mp4")):
            m = re.match(r"(.+)-s(\d+)-k25\.mp4$", os.path.basename(f))
            st = os.stat(f)
            if not m or now - st.st_mtime < 60 or st.st_size < 100000:
                continue  # still being written (the host export has no temp name)
            arm, seed = m.group(1), int(m.group(2))
            pool, rarm = rr, arm
            if arm == "speedoff":
                pool, rarm, arm = so_rows, "base", "speed-off"
            elif so and arm == "base":
                arm = so[0]
            elif so:
                continue  # a load-time arm's folder holds only its own clips
            r = next((x for x in reversed(pool) if x.get("arm") == rarm and x.get("seed") == seed), None)
            if r is None:
                continue  # no record of the render yet: next time
            if arm == "base":
                keys = "the base: ErosMax fast as served (" + ", ".join("%s=%s" % kv for kv in sorted(r.get("env", {}).items())) + ")"
            elif arm in PART_ENV:
                keys = so_keys(PART_ENV[arm])
            else:
                e = r.get("env", {})
                ch = ["%s=%s (base: %s)" % (k, v, base_env.get(k, "unset")) for k, v in sorted(e.items()) if base_env.get(k) != v]
                ch += ["%s unset (base: %s)" % (k, v) for k, v in sorted(base_env.items()) if k not in e]
                keys = ", ".join(ch) or "none"
            t = at(r["at"])
            if box == "blx04":
                jid = next((j for a, b, j in bj if a <= t <= b + 5), None)
                job = "blx04 broker job %s" % jid if jid else "blx04 broker job (id not matched)"
            else:
                tag = r.get("job") or "?"
                jid = kit_id(tag)
                job = "broker job tag %s%s" % (tag, " (id %s)" % jid if jid else "")
            clips.append(dict(box=box, arm=arm, seed=seed, src=f, keys=keys, job=job, rendered=t, exported=st.st_mtime,
                              wall=r.get("wall_s"), fsha=r.get("sha"), steps=r.get("steps"),
                              name="em4_%s_s%d_%s.mp4" % (arm, seed, box)))
    if not clips:
        print("EM4 nothing to place yet")
        return 0
    os.makedirs(EM, mode=0o700, exist_ok=True)
    os.chmod(EM, 0o700)
    new = []
    for c in clips:
        dst = os.path.join(EM, c["name"])
        c["sha"] = sha(c["src"])
        if not os.path.exists(dst) or sha(dst) != c["sha"]:
            tmp = dst + ".part"
            shutil.copyfile(c["src"], tmp)
            os.chmod(tmp, 0o600)
            os.replace(tmp, dst)
            new.append(c["name"])
        c["size"] = os.path.getsize(dst)
    boxes = sorted({c["box"] for c in clips})
    L = []
    L.append("ErosMax fast aliasing arms on the Momo seeds 42-44 (FastH3 task #1936, order o948 / message id 6358), 2026-12-15")
    L.append("Request: the Momo test request of task 1936 (its start picture and prompt, 10 s, 1344x768, low-step file v1t),")
    L.append("rendered by FastH3's own driver in broker jobs on test boxes, not at a serving front door. The base is ErosMax")
    L.append("fast as served (3 small + 1 full forwards, Euler, learned upscale). Each arm changes only the recipe keys listed")
    L.append("with it. Keys that start with T1936_X_ are switches of the task's own test patch, not of the tree.")
    L.append("Start noise: each clip starts from its seed's own noise, so the base and every arm of one seed on one box start")
    L.append("from the same noise. Compare an arm only with the base of the same box and seed (the base clips are named")
    L.append("em4_base_s<seed>_<box>.mp4).")
    L.append("so-vae64, so-hifi4 and so-accurate are the three parts of speed-off, each alone with everything else as served")
    L.append("(order of 15:22 PST). Their keys are read when the model is built, so each part has a job of its own; compare")
    L.append("it with the base clips of its box (same tree, same noise). They run on om-f3-gbh02 and on yyz2-c21u08.")
    L.append("noise-held: DO NOT READ the present noise-held clips. The switch (T1936_X_NOISE_HELD=1) does what it was")
    L.append("written to do: it copies the noise of one latent frame over all frames of the full-size pass. That pass starts")
    L.append("at about 72 % noise with one forward, and a noise pattern that is the same in every frame is kept as picture")
    L.append("content: the frame fills with noise. This is the result of the switch's design, not a reading of an arm; the")
    L.append("arm is not rendered again.")
    L.append("Files are the exported clips, as the through-the-export column of the task measures them: one encode from the")
    L.append("first-generation frames (hqdn3d, then the rounding 5x5 kernel at 0.25 as served today, libx264 veryfast crf 17")
    L.append("with the serving worker's x264-params, yuv420p). Copied here byte for byte (sha256 below).")
    L.append("All clips: 1344x768, 24 fps, 243 frames, 10.1 s, video only (no audio track).")
    L.append("The wall seconds are the driver's time for the clip (the first clip of a process holds its compiles); they are")
    L.append("not timing rows.")
    L.append("")
    for b in boxes:
        L.append("Box:   %s   tree %s   export made %s" % (b, TREES[b], EXPORT[b]))
    L.append("")
    order = lambda c: (c["box"], 0 if c["arm"] == "base" else 1, c["arm"], c["seed"])
    last = None
    for c in sorted(clips, key=order):
        head = (c["box"], c["arm"])
        if head != last:
            L.append("%s on %s%s" % (c["arm"], c["box"], "   (THE BASE of this box)" if c["arm"] == "base" else ""))
            L.append("  keys that differ from the base: %s" % c["keys"] if c["arm"] != "base" else "  recipe: %s" % c["keys"])
            last = head
        L.append("  seed %d  %s  %s" % (c["seed"], c["name"], c["job"]))
        L.append("           rendered %s (%s forwards, %s s wall), exported %s, start noise: seed %d's own, frames sha256 %s"
                 % (pst(c["rendered"]), c["steps"], c["wall"], pst(c["exported"]), c["seed"], c["fsha"]))
        L.append("           %d bytes  sha256 %s" % (c["size"], c["sha"]))
    L.append("")
    L.append("Written by tt-project/t1936/em4_1936.py at %s; later arms are added to this folder and this file as their" % pst(now))
    L.append("jobs end. Do not delete: the owner's agent measures and looks at these.")
    tmp = os.path.join(EM, "README.txt.part")
    with open(tmp, "w") as f:
        f.write("\n".join(L) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, os.path.join(EM, "README.txt"))
    have = sorted({(c["box"], c["arm"]) for c in clips})
    print("EM4 new %d total %d: %s" % (len(new), len(clips), "; ".join(
        "%s@%s s%s" % (a, b, ",".join(str(c["seed"]) for c in sorted(clips, key=order) if (c["box"], c["arm"]) == (b, a))) for b, a in have)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
