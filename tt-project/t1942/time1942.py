# Task 1942 timing table of one plan job (run1942.sh plan=..., both arms in the job):
#   time1942.py <job folder with plain/ and voice/> <out dir>
# Per clip: the stage split and the host state. Per plan letter (a: new pictures and voice, b: new pictures, the same
# voice from a new file, r: the inputs of the clip before again): each arm's mean, the gap of vs to p32, and the project's
# table and reconcile (fasth3_ab.py over the two untimed clips and that letter's clips, then fasth3-reconcile).
# Writes time.md and note.txt (the ROWS note's text) in <out dir>.
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

BIN = Path("/home/smarton/fasth3/tt-metal/tt-project/harness/bin")
UPSCALE = re.compile(r"learned latent upscale to \S+ ([\d.]+)s")
LETTERS = {
    "a": "new pictures, new voice a clip (the API allows it)",
    "b": "new pictures, same voice from a new file (a stream as the reference client sends it)",
    "r": "same inputs again",
}
COLS = ("wall", "text encode", "picture/voice encode", "small steps", "upscale", "full steps", "denoise other")
COLS += ("decode", "sound decode", "other", "export")
CHANGED = "encoder,vae_encode,audio,set-up,forwards"  # the parts a voice reference can move


def clips(folder):
    out = []
    for proc in ("plain", "voice"):
        for line in open(Path(folder) / proc / "rows.jsonl"):
            r = json.loads(line)
            if r.get("kind") == "clip" and r.get("plan"):
                out.append(r)
    return out


def split(r):
    sec, se, text = r["sections_s"], r["step_end_s"], " ".join(x for _, x in r["lines"])
    up = sum(float(x) for x in UPSCALE.findall(text))
    return {
        "wall": r["wall_s"],
        "text encode": sec.get("encoder", 0.0),
        "picture/voice encode": sec.get("vae_encode", 0.0),
        "small steps": se[2],
        "upscale": up,
        "full steps": se[4] - se[2] - up,
        "denoise other": sec["denoising"] - se[4],
        "decode": sec["vae"],
        "sound decode": sec.get("audio", 0.0),
        "other": r["wall_s"] - sum(sec.values()),
        "export": r.get("export_s") or 0.0,
        "small ms": round(1000 * (se[2] - se[0]) / 2),
        "full ms": round(1000 * (se[4] - se[3])),
    }


def record(r, job):
    sec = {k: r["sections_s"].get(k, 0.0) for k in ("encoder", "vae_encode", "denoising", "audio", "vae")}
    return {
        "arm": r["arm"],
        "seed": r["seed"],
        "kind": "timed" if r["timed"] else "warm",
        "job": job,
        "pid": r["pid"],
        "wall_s": r["wall_s"],
        "sections_s": sec,
        "step_end_s": r["step_end_s"],
        "stage_steps": [3, 2],
        "log": [x for _, x in r["lines"]],
        "load1": r["before"]["load1"],
        "mem_avail_gb": r["before"]["mem_avail_gb"],
    }


def main(folder, out):
    out, rows = Path(out), clips(folder)
    out.mkdir(parents=True, exist_ok=True)
    job = Path(folder).name
    text = ["| arm | clip | inputs | " + " | ".join(COLS) + " | small / full ms a forward | load1 | free GB | misses |"]
    text.append("|" + "---|" * (len(COLS) + 7))
    for r in rows:
        s = split(r)
        text.append(
            "| %s | s%d | %s | %s | %d / %d | %s | %s | %d |"
            % (
                r["arm"],
                r["seed"],
                r["plan"] if r["timed"] else "w (not timed)",
                " | ".join("%.2f" % s[c] for c in COLS),
                s["small ms"],
                s["full ms"],
                r["before"]["load1"],
                r["before"]["mem_avail_gb"],
                sum((r.get("misses") or {}).values()),
            )
        )
    seen, again = set(), {}  # vs clips whose voice has the bytes of an earlier clip's: its encode is kept rows
    for i, r in enumerate(rows):
        if r["arm"] == "vs" and r.get("voice_sha"):
            again[i] = r["voice_sha"] in seen
            seen.add(r["voice_sha"])
    gaps = []  # one line per plan letter for the ROWS note
    for letter, what in LETTERS.items():
        text.append("\n## %s: %s" % (letter, what))
        mean, count = {}, {}
        for arm in ("p32", "vs"):
            got = [split(r) for r in rows if r["arm"] == arm and r["plan"] == letter]
            if got:
                mean[arm], count[arm] = {c: statistics.mean(g[c] for g in got) for c in COLS}, len(got)
                walls = ", ".join("%.2f" % g["wall"] for g in got)
                text.append("%s: %d clips, wall %.2f s (%s)" % (arm, len(got), mean[arm]["wall"], walls))
        if len(mean) == 2:
            text.append("vs minus p32: " + ", ".join("%s %+.2f" % (c, mean["vs"][c] - mean["p32"][c]) for c in COLS))
            v, p = mean["vs"]["wall"], mean["p32"]["wall"]
            had = [again[i] for i, r in enumerate(rows) if i in again and r["plan"] == letter]
            text.append("vs: the voice has the bytes of an earlier clip's in %d of %d clips" % (sum(had), len(had)))
            gaps.append(
                "%s: vs %.2f s (%d clips, voice encode kept in %d), p32 %.2f s (%d), gap %+.2f s"
                % (what, v, count["vs"], sum(had), p, count["p32"], v - p)
            )
        recs = out / f"ab-{letter}.jsonl"
        recs.write_text("".join(json.dumps(record(r, job)) + "\n" for r in rows if r["plan"] in ("w", letter)))
        ab = [sys.executable, str(BIN / "fasth3_ab.py"), "table", str(recs)]
        text.append(subprocess.run(ab, capture_output=True, text=True).stdout.strip())
        if len(mean) == 2:
            doc = subprocess.run(ab + ["--reconcile", "p32", "vs", CHANGED], capture_output=True, text=True).stdout
            res = subprocess.run([str(BIN / "fasth3-reconcile")], input=doc, capture_output=True, text=True)
            said = res.stdout.strip() or "within 0.1 s"
            text.append("reconcile p32 -> vs over %s: %s (exit %d)" % (CHANGED, said, res.returncode))
    timed = [r for r in rows if r["timed"]]
    miss = {arm: sum(sum((r.get("misses") or {}).values()) for r in timed if r["arm"] == arm) for arm in ("p32", "vs")}
    load = [r["before"]["load1"] for r in timed] or [0]
    note = (
        "ROWS t1942 timing, %s on blx04, plain split (p32) and voice split (vs) in one job, raw rows (the read follows). "
        % job
    )
    note += "Whole clip, 10 s 1344x768, start + last pictures: " + "; ".join(gaps or ["no arm pair has timed clips"])
    note += ". Program-cache misses on timed clips: p32 %d, vs %d. Host load1 %.0f-%.0f." % (
        miss["p32"],
        miss["vs"],
        min(load),
        max(load),
    )
    (out / "note.txt").write_text(note + "\n")
    (out / "time.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
