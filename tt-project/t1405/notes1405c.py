"""notes1405c.py (task 1405, part C): the notes `ROWS mystic4 hedgehog` and `ROWS mystic4 orbit`, built from the sections
under mystic4/sections/ (every figure comes from there) plus the AI look of run 5065 (a subagent's look at the sheets,
strips, q-strips and the 30 face crops under mystic4/look/). Writes notes/rows-c-{hedgehog,orbit}.txt; posts nothing.
Verdict by RULE-MYSTIC4.txt: any failing line is a MISS; a fault the look finds only in text alone while every line
holds counts as a MISS for the landing; no commit and no note to sulphur, the coordinator decides."""
import re

R = "/home/smarton/fasth3/private/blur-textonly/mystic4"
N = "/home/smarton/fasth3/tt-metal/tt-project/t1405/notes"
JOB = "blx04 job 276 (label c3), head f0920c13c067"
RULE = ".../mystic4/RULE-MYSTIC4.txt (sha256 76e8ae82...)"


def body(path, drop):
    keep, skip = [], False
    for l in open(path).read().split("\n"):
        if l.startswith(("  first.py's own printed lines", "  faces for line (g)")):
            skip = True
            continue
        if skip and l.startswith("    "):
            continue
        skip = False
        if not l.strip() or l.startswith(drop):
            continue
        keep.append(l)
    return keep


# hedgehog
sec = body(R + "/sections/mystic-ex4-10s.txt", ("  NUMBERS:", "  pair s"))
assert any(l.startswith("  NUMBERS: every line holds by numbers") for l in open(R + "/sections/mystic-ex4-10s.txt"))
H = {k: next(l for l in sec if l.startswith("  %s " % k)) for k in ("H1", "H2", "H3", "H4", "H5", "H6")}
assert all(H[k].rstrip().endswith(": holds") for k in H), H
kept = re.search(r"text ([\d.]+) against pictures ([\d.]+)", H["H1"]).groups()
pct = {k: re.search(r"\(([+-][\d.]+%)\)", H[k]).group(1) for k in ("H2", "H3", "H4")}
luma = re.search(r"text (-?[\d.]+) against pictures (-?[\d.]+)", H["H6"]).groups()
head = ("ROWS mystic4 hedgehog: MISS for the landing. H1 to H6 all hold by numbers (background kept %s against %s, fur flicker %s, "
        "sign-text flicker %s, leaves flicker %s, whole-frame luma at frame 120 %s against %s grey levels from the picture; text alone "
        "against the picture in the prompt, 3-seed means, same noise), but the AI look finds faults only text alone has on s42 and s44, "
        "which RULE-MYSTIC4 counts as a miss for the landing, and the orbit scene misses two lines by numbers (ROWS mystic4 orbit). "
        "No cell commit, no note to sulphur: the coordinator decides. Served Mystic shape: v1tm025, start picture, one pass of 4 Euler "
        "forwards, 10 s 1344x768." % (kept[0], kept[1], pct["H2"], pct["H3"], pct["H4"], luma[0], luma[1]))
look = [
    "  AI look (a subagent's look at a 7-frame sheet a clip, one strip a pair and the strip of frames 60/121/181/242; read by an AI):",
    "    s42: at frame 24 all three windows sit on the same content in both arms; at the last frame (242) head fur and sign match, the "
    "leaves window does not (picture arm: blurred green potted plants on a shelf; text arm: red flowers in pots). Picture arm: the "
    "banner fades out at frame 121 and plant shelves replace it by 181. Text arm: the banner stays to the end, a plant shelf replaces "
    "the wood panels from 121. Both push the camera in from about 121 and change the price card's digits. Only text alone has: the "
    "banner's 'Home & Garden' line garbled from frame 181. Only the picture arm has: the banner lost from 121 and a blurrier background.",
    "    s43: frame 24 matches; at 242 head fur and sign match, the leaves window does not (white flowers in the picture arm, red and "
    "orange flowers in the text arm). Both arms: the banner turns see-through at 121 and plant shelves with a small distant banner "
    "replace it by 181, with a push-in; the sign stays; the price card garbles. No fault in one arm only.",
    "    s44: frame 24 matches; at 242 all three windows sit on the same kind of content. Both arms: between frames 60 and 121 the banner "
    "and stall jump to a plant-shelf aisle like a cut; the sign and price card stay. Only text alone has: a plant leaf in front of the "
    "sign's right edge from 121 and a lighter, whiter background. Only the picture arm has: a stronger zoom.",
    "    All seeds: text alone adds no fault on the hedgehog itself; both arms repaint the background as plant shelves from about frame "
    "121 (the text arm keeps the banner longer on s42).",
]
tail = ("  Reference: TT Console's 10 s row (head fur 2.39 / 2.45 / 2.31 at frames 8 / 24 / 120, kept 0.64 / 0.62 / 0.84 at seeds 42 / 43 / "
        "44). Job: %s. Pairs (picture in prompt left, text alone right): %s/pairs/mystic-ex4-10s-s{42,43,44}.mp4 (the look's faults: s42 "
        "and s44); sheets and strips: %s/look/mystic-ex4-10s-s<seed>-{sheet,strip,q-strip}.jpg; section %s/sections/mystic-ex4-10s.txt; "
        "rule %s" % (JOB, R, R, R, RULE))
open(N + "/rows-c-hedgehog.txt", "w").write("\n".join([head] + sec + look + [tail]) + "\n")

# orbit
src = R + "/sections/mystic-ex6-10s.txt"
sec = body(src, ("  NUMBERS:", "  pair s"))
raw = open(src).read()
assert "NUMBERS: MISSES by numbers: (a) brightness, (d) kept" in raw
f120 = re.search(r"whole frame f120 +picture +(-?[\d.]+) +text +(-?[\d.]+) +difference +(-?[\d.]+) +FAIL +mean NOT ok, seeds ok (\d) of 3", raw).groups()
kd = re.search(r"kept_min +picture +([\d.]+) +text +([\d.]+) +difference +(-?[\d.]+) +FAIL", raw).groups()
head = ("ROWS mystic4 orbit: MISSES by numbers, lines (a) and (d). (a) brightness: whole-frame luma at frame 120 is %s grey levels from "
        "the picture with text alone against %s with the picture in the prompt (%s, over the 2.0 allowed; %s of 3 seeds pass); the other "
        "5 cells pass. (d) background kept: %s against %s (%s). Lines (b) detail, (c) flicker and (e) motion hold; (g) faces holds (AI "
        "look: all 30 crops whole, no frame where text alone garbles a face the picture arm keeps); (f) dynamic_degree follows in ROWS "
        "mystic4-motion. No cell commit, no note to sulphur: the coordinator decides. Served Mystic shape: v1tm025, start picture, one "
        "pass of 4 Euler forwards, 10 s 1344x768; 3 seeds, same noise." % (f120[1], f120[0], f120[2], f120[3], kd[1], kd[0], kd[2]))
look = [
    "  (g) faces (AI look at the 30 2x crops of a 224x224 window at frames 120, 150, 152, 154, 180; 13 windows placed by OpenCV's "
    "cascade, 17 by eye, none 'not visible'): every crop reads as a whole face (some in profile); text alone garbles a face the "
    "picture arm keeps whole at no frame; none garbled in both arms. Told: on s43 and s44 at frames 150 to 154 the text arm shows her "
    "face from the front where the picture arm shows a profile; no clearly different person in one arm only. Contact sheets: "
    "%s/look/faces/mystic-ex6-10s-s{42,43,44}-faces.jpg; crops and windows: .../look/faces/ and faces.json; the windows' x,y are in the "
    "section file." % R,
    "  AI look (a subagent's look at the strips of frames 60/121/181/242, both arms, three seeds; read by an AI): both arms keep the same "
    "woman, yak and place on every seed, the camera moves as asked, brightness is steady to the eye, nothing is garbled or lost; no "
    "fault only text alone has and none only the picture arm has. The look does not turn the two misses into a hold.",
]
tail = ("  No TT Console clip of the orbit scene exists. Job: %s. Pairs (picture in prompt left, text alone right; all three seeds miss "
        "line (a) at frame 120): %s/pairs/mystic-ex6-10s-s{42,43,44}.mp4; strips: %s/look/mystic-ex6-10s-s<seed>-q-strip.jpg; section "
        "%s/sections/mystic-ex6-10s.txt; rule %s" % (JOB, R, R, R, RULE))
open(N + "/rows-c-orbit.txt", "w").write("\n".join([head] + sec + look + [tail]) + "\n")
for n in ("hedgehog", "orbit"):
    t = open("%s/rows-c-%s.txt" % (N, n)).read()
    print(n, len(t), "chars", t.count("\n"), "lines")
