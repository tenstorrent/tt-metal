"""notes1405m.py (task 1405, part B): the four `ROWS lengths Mystic <N>s` notes, built from the sections post1405.py wrote
(lengths/sections/mystic-ex4-<N>s.txt: every figure comes from there) plus the AI look of run 5065 (a subagent's look at
the sheets and strips under lengths/look/). Writes notes/rows-m-<N>.txt; posts nothing. Verdict by RULE-LENGTHS.txt: a
window the look finds off the same scene, or a fault only text alone has, makes the length open, never a pass or a miss.
No narrowing follows from these rows (the coordinator's decision of 05:15 PST 12-06)."""
import re

R = "/home/smarton/fasth3/private/blur-textonly/lengths"
N = "/home/smarton/fasth3/tt-metal/tt-project/t1405/notes"
LOOK = {
    15: ("OPEN by the rule's letter: the look finds the sign window off the same scene at the last frame on both seeds, so L3 is named open",
         "at frame 24 all three windows sit on the same content in both arms; at the last frame (361) the sign window does not on either seed: "
         "the picture arm shows wall and the card's edge (on s42 the green card has left the frame), the text arm shows the card's text. Both arms "
         "drift and repaint the wall (from about frame 90 on s42 and 181 on s43: the camera pushes in and the Greenfield sign leaves the top). "
         "No fault only text alone has; the hedgehog stays intact in both arms."),
    4: ("OPEN by the rule's letter: the look finds the sign window off the same scene at the last frame on s42 (the picture arm has drifted), so L3 is named open",
        "at frame 24 all three windows sit on the same content in both arms; at the last frame (106) on s42 the sign window does not (the picture "
        "arm has drifted: wall and the card's edge; the text arm shows the card's text); s43 matches at both frames. The picture arm drifts and "
        "repaints the wall on s42 from about frame 53; the text arm keeps its background on both seeds. No fault only text alone has (the price "
        "card's digits change in both arms on s43)."),
    8: ("OPEN by the rule's letter: the look finds the leaves window off the same scene at the last frame on s42 (L4 named open) and faults only text alone has (frames named in the look line)",
        "at frame 24 all three windows sit on the same content in both arms; at the last frame (191) on s42 the leaves window does not (picture "
        "arm: red flowers; text arm: a bare wall panel and post); s43 matches at both frames. Both arms drift on s42 (the picture arm from about "
        "frame 48, the wall repainted and the sign gone by 191; the text arm from about frame 96, the sign pushed up and a plant shelf behind); "
        "both keep the background on s43. Only text alone has: on s42 a small grey object behind the hedgehog at frame 96 and the left-hand "
        "flowers lost; on s43 a '$' added to the price card from frame 96 (the card's digits change in both arms)."),
    6: ("PASSES: L1 to L4 hold and the look finds the windows on the same scene and no fault only text alone has",
        "all three windows sit on the same kind of content in both arms at frame 24 and at the last frame (157; on s42 the picture arm's view "
        "has shifted there); the picture arm drifts on s42 from about frame 118 (the sign pushed up, the wall repainted); the text arm keeps "
        "its background on both seeds; no fault only text alone has."),
}
for n, (verdict, look) in LOOK.items():
    sec = open("%s/sections/mystic-ex4-%ds.txt" % (R, n)).read().split("\n")
    assert any(l.startswith("  NUMBERS: every line holds by numbers") for l in sec), n
    L = {k: next(l for l in sec if l.startswith("  %s " % k)) for k in ("L1", "L2", "L3", "L4")}
    kept = re.search(r"text ([\d.]+) against pictures ([\d.]+)", L["L1"]).groups()
    pct = {k: re.search(r"\(([+-][\d.]+%)\)", L[k]).group(1) for k in ("L2", "L3", "L4")}
    keep, skip = [], False
    for l in sec:
        if l.startswith("  first.py's own printed lines"):
            skip = True
            continue
        if skip and l.startswith("    "):
            continue
        skip = False
        if l.startswith(("  NUMBERS:", "  pair s")) or not l.strip():
            continue
        keep.append(l)
    head = ("ROWS lengths Mystic %ds: %s. By numbers L1 to L4 all hold: background kept %s against %s, fur flicker %s, sign-text flicker %s, "
            "leaves flicker %s (text alone against the picture in the prompt, 2-seed means, same noise). No narrowing commit: the coordinator "
            "decides. This is the tree's 8 + 3 cell for Mystic; serving has run Mystic in one pass since 12:39 PST 12-05 (sulphur's commit "
            "c8a6387c4), so no served request reaches this cell today."
            % (n, verdict, kept[0], kept[1], pct["L2"], pct["L3"], pct["L4"]))
    tail = ("  AI look (a subagent's look at 7 frames a clip and one strip a pair, both seeds): " + look + "\n"
            "  No TT Console clip exists at this length; its 10 s row (head fur 2.39 / 2.45 / 2.31 at frames 8 / 24 / 120, kept 0.64 / 0.62 / 0.84) "
            "is the only reference. Job: blx04 job 273, head f0920c13c067. Pairs (picture in prompt left, text alone right): "
            "%s/pairs/mystic-ex4-%ds-s{42,43}.mp4; sheets and strips under .../lengths/look/; rule .../lengths/RULE-LENGTHS.txt (sha256 414b4062...); "
            "table .../lengths/TABLE-LENGTHS.txt" % (R, n))
    out = "\n".join([head] + keep + [tail]) + "\n"
    open("%s/rows-m-%d.txt" % (N, n), "w").write(out)
    print(n, len(out))
