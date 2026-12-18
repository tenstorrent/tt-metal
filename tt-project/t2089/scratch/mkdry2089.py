#!/usr/bin/env python3
"""Task 2089: build scratch/dry2089.py from task 2086's dry run (same stand-ins and checks; new plan and runs)."""
from pathlib import Path

S = Path("/home/smarton/fasth3/tt-metal/tt-project/t2086/scratch/dry2086.py").read_text()
S = S.replace("2086", "2089").replace("flash-scene", "flash-word")


def sub(text, old, new):
    assert text.count(old) == 1, (old[:60], text.count(old))
    return text.replace(old, new)


S = sub(S, 'EVERY = "J:42,M:42,HM:42,MK:42,PM:42,PHK:42,PHM:42,PMK:42"',
        'EVERY = "J:42,K:42,W1:42,W2:42,W3:42,JW:42,W1:43,W1:44,W2:43,W2:44,W3:43,W3:44,JW:43,JW:44"')
p0 = S.index("PLAN = {")
p1 = S.index("}\n", p0) + 2
S = S[:p0] + '''WORDS = Path("/home/smarton/fasth3/data/t2089/in")  # the wording arms' prompt files
PLAN = {
    "J": (HEDGEHOG, P432, "fl"),
    "K": (HEDGEHOG, P1785, "fl"),
    "W1": (HEDGEHOG, WORDS / "prompt-W1.txt", "fl"),
    "W2": (HEDGEHOG, WORDS / "prompt-W2.txt", "fl"),
    "W3": (HEDGEHOG, WORDS / "prompt-W3.txt", "fl"),
    "JW": (HEDGEHOG, WORDS / "prompt-JW.txt", "fl"),
}
''' + S[p1:]
t0 = S.index("# The inputs tell the arms apart")
S = S[:t0] + r'''# The inputs tell the arms apart: six prompts; each wording arm is its base with only the planned words changed.
T = {a: text(PLAN[a][1]) for a in PLAN}
assert len(set(T.values())) == 6
assert _hash(T["J"].encode()).startswith("f5588a0c87f7") and _hash(T["K"].encode()).startswith("9bd674c4bec1")  # jobs 432, 491
K_OLD = 'says clearly, in a calm voice: "The quick delivery'
J_OLD = 'and says cheerfully: "Welcome to Greenfield!'
WORD = {
    "W1": ("K", K_OLD, 'says clearly, in a calm voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "W2": ("K", K_OLD, 'says clearly, in an adult man\'s calm low voice: "The quick delivery'),
    "W3": ("K", K_OLD, 'says clearly, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "JW": ("J", J_OLD, 'and says cheerfully, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "Welcome to Greenfield!'),
}
for arm, (base, old, new) in WORD.items():
    assert T[base].count(old) == 1 and T[arm] == T[base].replace(old, new) != T[base], arm
assert [T[a].count("<Audio 1>") for a in ("J", "K", "W1", "W2", "W3", "JW")] == [0, 0, 1, 0, 1, 1]
assert [T[a].count("adult man's calm low voice") for a in ("J", "K", "W1", "W2", "W3", "JW")] == [0, 0, 0, 1, 1, 1]

# Run 1: the job as it is sent: the warm clip, then the 14 clips.
clips = [(c.split(":")[0], int(c.split(":")[1])) for c in EVERY.split(",")]
mod, rows = run(EVERY, "dry1")
assert (OUT / "done").read_text() == "dry1\n" and not (OUT / "stopped").exists()
assert sorted(mod.ARMS) == sorted(PLAN) and mod.CLIPS == clips, mod.CLIPS
assert [r["name"] for r in rows] == [f"flash-word-{a}-s{s}" for a, s in clips], [r["name"] for r in rows]
assert [c["seed"] for c in CALLS] == [41] + [s for _, s in clips], [c["seed"] for c in CALLS]
check_warm(mod, CALLS[0], OUT, "dry1")
for i, (call, row) in enumerate(zip(CALLS[1:], rows)):
    check_clip(mod, call, row, "dry1", i + 1, OUT)
assert [len(c["refs"]) for c in CALLS] == [3] * 15, [c["form"] for c in CALLS]
assert len({c["prompt"] for c in CALLS[1:]}) == 6 and len({(c["prompt"], c["seed"]) for c in CALLS[1:]}) == 14
assert len({str(c["refs"]) for c in CALLS}) == 1  # job 432's pictures and voice in every call
assert [r["swapped"] for r in rows] == [[]] + [["prompt"]] * 13, [r["swapped"] for r in rows]
names = {r["name"] for r in rows}
assert {p.name for p in (OUT / "frames").iterdir()} == {f"{n}.yuv" for n in names}
assert {p.name for p in (OUT / "sound").iterdir()} == {f"{n}-raw.{e}" for n in names for e in ("wav", "npy")}
assert {p.name for p in (OUT / "lat").iterdir()} == names and {p.stem for p in OUT.glob("*.mp4")} <= names
results = [json.loads(x) for x in (OUT / "results.jsonl").read_text().splitlines()]
assert [x["row"] for x in results] == ["warm"] + ["clip"] * 14 and [x.get("name") for x in results[1:]] == [r["name"] for r in rows]
setup = [json.loads(x) for x in (OUT / "setup.jsonl").read_text().splitlines()]
assert len(setup) == 1 and setup[0]["clips"] == setup[0]["todo"] == [[a, s] for a, s in clips]
assert sorted(setup[0]["inputs"]) == sorted(PLAN)
print("run 1: warm clip (seed 41, job 432's request), then 14 clips; each call got its arm's prompt and job 432's pictures and voice")
if [r["name"] for r in rows if "mp4_error" in r]:
    print("  note: no MP4 here:", rows[0]["mp4_error"])

n = len(CALLS)
mod, rows = run(EVERY, "dry2")  # all on disk: no model, no call
assert len(CALLS) == n and len(rows) == 14 and (OUT / "done").read_text() == "all on disk\n"

# A job that runs out of time after four clips, and its resend: the warm clip again, then the other ten clips.
mod, rows = run(EVERY, "dry5", out=OUT_B, late_after=4)
assert [c["seed"] for c in CALLS[n:]] == [41] + [42] * 4 and [(r["arm"], r["seed"]) for r in rows] == clips[:4] and not (OUT_B / "done").exists()
stopped = (OUT_B / "stopped").read_text()
assert stopped.startswith("OutOfTime") and "flash-word-W3-s42" in stopped, stopped
n = len(CALLS)
mod, rows = run(EVERY, "dry6", out=OUT_B)
assert [c["seed"] for c in CALLS[n:]] == [41] + [s for _, s in clips[4:]]
assert [(r["arm"], r["seed"]) for r in rows] == clips and [r["job"] for r in rows] == ["dry5"] * 4 + ["dry6"] * 10
check_warm(mod, CALLS[n], OUT_B, "dry6")
for i, (call, row) in enumerate(zip(CALLS[n + 1 :], rows[4:])):
    check_clip(mod, call, row, "dry6", i + 1, OUT_B)
assert (OUT_B / "done").read_text() == "dry6\n" and not (OUT_B / "stopped").exists()
print("stop on the time limit after 4 clips, then the resend (warm clip + the other 10 clips): as planned;", stopped.strip())
shutil.rmtree(OUT)
shutil.rmtree(OUT_B)
print("dry run passed: 14 clips of drive2089.py, each with its arm's prompt and job 432's pictures, voice and reference list")
'''
Path(__file__).with_name("dry2089.py").write_text(S)
print("ok", len(S))
