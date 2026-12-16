# Task 1949 timing table of one plan job (run1949.sh plan=..., every arm in the job):
#   time1949.py <job folder with plain/, voice/ and voice8/> <out dir>
# Arms: p32 the plain split twin; vs the voice split with the voice encoder's time split off (MINIMAX_H3_AUDIO_T_SHARD=0,
# as serving pins it); vs8 the same with it on (=1, a process of its own). Per clip: the stage split, the tree's
# reference encode seconds (pictures and voice in one figure) and the host state. Per plan letter (a: new pictures and
# voice, b: new pictures, the same voice from a new file, r: the inputs of the clip before again): each arm's mean, the
# gap of each voice arm to p32, and the project's table and reconcile (fasth3_ab.py over the untimed clips and that
# letter's clips, then fasth3-reconcile). The voice encode alone is reference encode of a minus that of b.
# Writes time.md and note.txt (the ROWS note's text) in <out dir>; a file QUIET in the job folder (the QUIET row of a
# broker-box job) goes into both.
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
REF = re.compile(r"ref2va: reference encode ([\d.]+) s")
VOICE_ARMS = {"vs": "encoder split off", "vs8": "encoder split on"}
LINE = 0.5  # the order's line for a new voice: gap to the plain twin in seconds


def loads(folder):
    out = []
    for proc in ("plain", "voice8", "voice"):
        f = Path(folder) / proc / "rows.jsonl"
        out += (
            [r for r in map(json.loads, open(f)) if r.get("kind") in ("load", "cut", "stopped", "failed")]
            if f.exists()
            else []
        )
    return out


def clips(folder):
    out = []
    for proc in ("plain", "voice8", "voice"):
        f = Path(folder) / proc / "rows.jsonl"
        for line in open(f) if f.exists() else ():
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
        "ref encode": sum(float(x) for x in REF.findall(text)) if REF.search(text) else None,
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
    out, rows, heads = Path(out), clips(folder), loads(folder)
    out.mkdir(parents=True, exist_ok=True)
    job = Path(folder).name
    box = next((r["box"] for r in heads if r.get("box")), "g15blx04")
    quiet = (Path(folder) / "QUIET").read_text().strip() if (Path(folder) / "QUIET").exists() else ""
    text = ["box %s, job folder %s" % (box, job)]
    for r in heads:
        if r["kind"] == "load":
            text.append(
                "load %s %s: encoder time split %s (key %s), load %.1f s, warm %s s, AICLK %s, load1 %s"
                % (
                    r["proc"],
                    ",".join(r["arms"]),
                    r.get("audio_t_shard"),
                    r.get("audio_t_shard_key"),
                    r["load_s"],
                    r.get("warm_split_voice_s"),
                    r.get("aiclk"),
                    r.get("load1"),
                )
            )
        else:
            text.append("%s: %s" % (r["kind"], json.dumps({k: v for k, v in r.items() if k != "kind"})[:300]))
    text += ["QUIET row: " + quiet] if quiet else []
    text.append(
        "\n| arm | clip | inputs | "
        + " | ".join(COLS)
        + " | reference encode | small / full ms a forward | load1 | free GB | misses |"
    )
    text.append("|" + "---|" * (len(COLS) + 8))
    for r in rows:
        s = split(r)
        text.append(
            "| %s | s%d | %s | %s | %s | %d / %d | %s | %s | %d |"
            % (
                r["arm"],
                r["seed"],
                r["plan"] if r["timed"] else "w (not timed)",
                " | ".join("%.2f" % s[c] for c in COLS),
                "-" if s["ref encode"] is None else "%.2f" % s["ref encode"],
                s["small ms"],
                s["full ms"],
                r["before"]["load1"],
                r["before"]["mem_avail_gb"],
                sum((r.get("misses") or {}).values()),
            )
        )
    seen, again = (
        {},
        {},
    )  # voice clips whose voice has the bytes of an earlier clip's of the arm: its encode is kept rows
    for i, r in enumerate(rows):
        if r["arm"] in VOICE_ARMS and r.get("voice_sha"):
            again[i] = r["voice_sha"] in seen.setdefault(r["arm"], set())
            seen[r["arm"]].add(r["voice_sha"])
    arms = ["p32"] + [v for v in VOICE_ARMS if any(r["arm"] == v for r in rows)]
    gaps, ref, verdict, twin = [], {}, [], None  # gaps: one line per plan letter and voice arm for the ROWS note
    for letter, what in LETTERS.items():
        text.append("\n## %s: %s" % (letter, what))
        mean, count = {}, {}
        for arm in arms:
            got = [split(r) for r in rows if r["arm"] == arm and r["plan"] == letter]
            if got:
                mean[arm], count[arm] = {c: statistics.mean(g[c] for g in got) for c in COLS}, len(got)
                walls = ", ".join("%.2f" % g["wall"] for g in got)
                text.append("%s: %d clips, wall %.2f s (%s)" % (arm, len(got), mean[arm]["wall"], walls))
                enc = [g["ref encode"] for g in got if g["ref encode"] is not None]
                if enc:
                    ref[arm, letter] = statistics.mean(enc)
                    text.append(
                        "%s: reference encode %.2f s (%s)" % (arm, ref[arm, letter], ", ".join("%.2f" % e for e in enc))
                    )
        if letter == "a" and "p32" in mean:
            twin = (mean["p32"], count["p32"])
        if (
            letter == "b" and "p32" not in mean and twin
        ):  # the plain arm has no voice: its new-pictures clips are b's twin
            mean["p32"], count["p32"] = twin
            text.append("p32: its a clips (new pictures) stand in, wall %.2f s" % twin[0]["wall"])
        recs = out / f"ab-{letter}.jsonl"
        both = ("w", letter) + (("a",) if letter == "b" else ())
        recs.write_text(
            "".join(
                json.dumps(record(r, job)) + "\n"
                for r in rows
                if r["plan"] == letter or (r["plan"] in both and r["arm"] == "p32") or r["plan"] == "w"
            )
        )
        ab = [sys.executable, str(BIN / "fasth3_ab.py"), "table", str(recs)]
        text.append(subprocess.run(ab, capture_output=True, text=True).stdout.strip())
        for v in arms[1:]:
            if v not in mean or "p32" not in mean:
                continue
            text.append("%s minus p32: " % v + ", ".join("%s %+.2f" % (c, mean[v][c] - mean["p32"][c]) for c in COLS))
            had = [again[i] for i, r in enumerate(rows) if i in again and r["plan"] == letter and r["arm"] == v]
            text.append("%s: the voice has the bytes of an earlier clip's in %d of %d clips" % (v, sum(had), len(had)))
            gap = mean[v]["wall"] - mean["p32"]["wall"]
            gaps.append(
                "%s, %s: %.2f s (%d) against p32 %.2f s (%d), gap %+.2f s"
                % (letter, VOICE_ARMS[v], mean[v]["wall"], count[v], mean["p32"]["wall"], count["p32"], gap)
            )
            if letter == "a":
                verdict.append("%s %+.2f s (%s)" % (VOICE_ARMS[v], gap, "under" if gap <= LINE else "over"))
            doc = subprocess.run(ab + ["--reconcile", "p32", v, CHANGED], capture_output=True, text=True).stdout
            res = subprocess.run([str(BIN / "fasth3-reconcile")], input=doc, capture_output=True, text=True)
            said = res.stdout.strip() or "within 0.1 s"
            text.append("reconcile p32 -> %s over %s: %s (exit %d)" % (v, CHANGED, said, res.returncode))
    enc, short = [], []
    for v in arms[1:]:
        if (v, "a") in ref:
            kept = ref.get((v, "b"))
            alone = (
                ""
                if kept is None
                else ", voice alone %.2f s (minus %.2f s with the voice kept)" % (ref[v, "a"] - kept, kept)
            )
            enc.append("%s %.2f s%s" % (VOICE_ARMS[v], ref[v, "a"], alone))
            short.append(
                "%s %.2f s%s"
                % (
                    VOICE_ARMS[v][14:],
                    ref[v, "a"],
                    "" if kept is None else " (voice alone %.2f)" % (ref[v, "a"] - kept),
                )
            )
    text.append("\nreference encode of a new voice with new pictures: " + ("; ".join(enc) or "no rows"))
    text.append("new voice against the %.1f s line: %s" % (LINE, "; ".join(verdict) or "no arm pair has timed clips"))
    timed = [r for r in rows if r["timed"]]
    miss = {arm: sum(sum((r.get("misses") or {}).values()) for r in timed if r["arm"] == arm) for arm in arms}
    load = [r["before"]["load1"] for r in timed] or [0]
    clk = sorted({c for r in heads if r["kind"] == "load" for c in (r.get("aiclk") or [])})
    note = (
        "ROWS t1949 timing, %s on %s, one job, raw rows: plain split twin (p32) and the voice split with the voice "
        % (job, box)
    )
    note += (
        "encoder's time split off / on (MINIMAX_H3_AUDIO_T_SHARD 0 / 1). a = new pictures and a new voice each clip, "
    )
    note += "b = same voice from a new file. Whole clip, 10 s 1344x768, start + last: "
    note += "; ".join(gaps or ["no arm pair has timed clips"])
    note += ". Reference encode, new voice: %s. Against the %.1f s line: %s." % (
        "; ".join(short) or "no rows",
        LINE,
        "; ".join(verdict) or "no rows",
    )
    note += " Misses on timed clips: %s. Load1 %.0f-%.0f, AICLK %s. %s" % (
        ", ".join("%s %d" % (a, miss[a]) for a in arms),
        min(load),
        max(load),
        "-".join(map(str, clk[:: max(1, len(clk) - 1)])) or "not read",
        ("QUIET row: " + quiet)
        if quiet
        else ("No QUIET row on blx04." if box == "g15blx04" else "QUIET row missing: not clean."),
    )
    (out / "note.txt").write_text(note + "\n")
    (out / "time.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
