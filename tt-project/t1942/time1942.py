# Task 1942 timing table of one plan job (run1942.sh plan=..., every arm in the job):
#   time1942.py <job folder with plain/, voice/ and voice8/> <out dir>
# Arms: p32 the plain split twin; vs the voice split with the voice encoder's time split off (MINIMAX_H3_AUDIO_T_SHARD=0,
# as serving pins it); vs8 the same with it on (=1, a process of its own). Per clip: wall, the tree's reference encode
# seconds (pictures and voice in one figure), export and the host state. Per plan letter (a: new pictures and voice,
# b: new pictures, the same voice from a new file): each arm's mean, and the project's table and reconcile (fasth3_ab.py
# over the untimed clips and that letter's clips, then fasth3-reconcile), which give the stage split. A voice arm's gap
# to p32 and its verdict against the line are given only when every process's load row records the same padding ladder
# and sound-trace state: else the arms are not like for like. The voice encode alone is reference encode of a minus
# that of b.
# Writes time.md and note.txt (the ROWS note's text) in <out dir>.
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

BIN = Path("/home/smarton/fasth3/tt-metal/tt-project/harness/bin")
LETTERS = {
    "a": "new pictures, new voice a clip (the API allows it)",
    "b": "new pictures, same voice from a new file (a stream as the reference client sends it)",
}
CHANGED = "encoder,vae_encode,audio,set-up,forwards"  # the parts a voice reference can move
REF = re.compile(r"ref2va: reference encode ([\d.]+) s")
VOICE_ARMS = {"vs": "encoder split off", "vs8": "encoder split on"}
LINE = 0.5  # the order's line for a new voice: gap to the plain twin in seconds
UNLIKE = "not like for like (the processes' load rows differ in padding ladder or sound trace, or lack them)"


def loads(folder):
    out = []
    for proc in ("plain", "voice8", "voice"):
        f = Path(folder) / proc / "rows.jsonl"
        out += (
            [r for r in map(json.loads, open(f)) if r.get("kind") in ("load", "stopped", "failed")]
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


def ref_encode(r):
    got = REF.findall(" ".join(x for _, x in r["lines"]))
    return sum(map(float, got)) if got else None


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
    setup = {(tuple(r.get("ladder") or ()), r.get("trace_audio")) for r in heads if r["kind"] == "load"}
    like = len(setup) == 1 and all(x not in ((), None) for x in next(iter(setup)))
    text = ["box %s, job folder %s" % (box, job)]
    for r in heads:
        if r["kind"] == "load":
            text.append(
                "load %s %s: encoder time split %s (key %s), padding ladder %s, sound trace %s, load %.1f s, "
                "warm %s s, AICLK %s, load1 %s"
                % (
                    r["proc"],
                    ",".join(r["arms"]),
                    r.get("audio_t_shard"),
                    r.get("audio_t_shard_key"),
                    "of %d rungs" % len(r["ladder"]) if r.get("ladder") else "not recorded",
                    r.get("trace_audio", "not recorded"),
                    r["load_s"],
                    r.get("warm_split_voice_s"),
                    r.get("aiclk"),
                    r.get("load1"),
                )
            )
        else:
            text.append("%s: %s" % (r["kind"], json.dumps({k: v for k, v in r.items() if k != "kind"})[:300]))
    text.append("\n| arm | clip | inputs | wall | reference encode | export | load1 | free GB | misses |")
    text.append("|" + "---|" * 9)
    for r in rows:
        enc = ref_encode(r)
        text.append(
            "| %s | s%d | %s | %.2f | %s | %.2f | %s | %s | %d |"
            % (
                r["arm"],
                r["seed"],
                r["plan"] if r["timed"] else "w (not timed)",
                r["wall_s"],
                "-" if enc is None else "%.2f" % enc,
                r.get("export_s") or 0.0,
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
            got = [r for r in rows if r["arm"] == arm and r["plan"] == letter]
            if got:
                walls = [r["wall_s"] for r in got]
                mean[arm], count[arm] = statistics.mean(walls), len(got)
                text.append(
                    "%s: %d clips, wall %.2f s (%s)" % (arm, len(got), mean[arm], ", ".join("%.2f" % w for w in walls))
                )
                enc = [e for e in map(ref_encode, got) if e is not None]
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
            text.append("p32: its a clips (new pictures) stand in, wall %.2f s" % twin[0])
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
            had = [again[i] for i, r in enumerate(rows) if i in again and r["plan"] == letter and r["arm"] == v]
            text.append("%s: the voice has the bytes of an earlier clip's in %d of %d clips" % (v, sum(had), len(had)))
            gap = mean[v] - mean["p32"]
            gaps.append(
                "%s, %s: %.2f s (%d), p32 %.2f s (%d), %s"
                % (
                    letter,
                    VOICE_ARMS[v],
                    mean[v],
                    count[v],
                    mean["p32"],
                    count["p32"],
                    "gap %+.2f s" % gap if like else "not like for like",
                )
            )
            if letter == "a" and like:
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
    said = "; ".join(verdict) or ("no arm pair has timed clips" if like else UNLIKE)
    text.append("\nreference encode of a new voice with new pictures: " + ("; ".join(enc) or "no rows"))
    text.append("new voice against the %.1f s line: %s" % (LINE, said))
    timed = [r for r in rows if r["timed"]]
    miss = {arm: sum(sum((r.get("misses") or {}).values()) for r in timed if r["arm"] == arm) for arm in arms}
    load = [r["before"]["load1"] for r in timed] or [0]
    clk = sorted({c for r in heads if r["kind"] == "load" for c in (r.get("aiclk") or [])})
    note = (
        "ROWS t1942 timing, %s on %s, one job, raw rows: plain split twin (p32) and the voice split with the voice "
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
        said,
    )
    note += " Misses on timed clips: %s. Load1 %.0f-%.0f, AICLK %s." % (
        ", ".join("%s %d" % (a, miss[a]) for a in arms),
        min(load),
        max(load),
        "-".join(map(str, clk[:: max(1, len(clk) - 1)])) or "not read",
    )
    (out / "note.txt").write_text(note + "\n")
    (out / "time.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
