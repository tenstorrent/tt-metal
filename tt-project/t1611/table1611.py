"""Task 1611: SHAPES-72.txt from shapes72.json (tokens1611.py) and the renders on record (RENDERED below, read
from tasks 1488, 1526, 1560, 1574, 1584 and 1603 at 02:51 EST 12-09, task 1630 at 06:45 EST 12-09, task 1622 at 07:50 EST 12-09). Run: python3 -I table1611.py <out file>"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "shapes72.json").read_text())
meta, rows = d["meta"], d["rows"]
LARGE = ("1536x672", "1344x768", "768x1344")
ONE = "seed 44 only (task 1584): {}; seeds 42, 43: task 1603, {}"
# (kind, seconds, size) -> on-against-off renders on record
RENDERED = {
    ("text", 15, "1344x768"): "YES seeds 44, 42, 43 (tasks 1526, 1560): landed on these",
    ("text", 15, "1536x672"): "YES seeds 44, 42, 43 (tasks 1584, 1603): every line holds on the three-seed mean",
    ("text", 15, "768x1344"): "YES seeds 44, 42, 43 (tasks 1584, 1603): one MISS, not a hold (flicker leaves x1.039: 0.141 past the line, within 3 times the dense spread; the whole on-off difference 0.594 is beyond 3 times it)",
    ("text", 14, "1344x768"): "YES seeds 44, 42, 43 (tasks 1584, 1603): one MISS, not a hold (kept_min -0.026: 0.006 past the line, inside the dense spread; the whole difference is just beyond it)",
    ("text", 14, "768x1344"): "YES seeds 44, 42, 43 (tasks 1584, 1603): one MISS, not a hold (kept_min -0.069: beyond the dense spread, within 3 times it on either reading)",
    ("text", 14, "1536x672"): "seed 44 only (task 1584): every row inside; no further seed planned",
    ("text", 10, "1344x768"): "YES seeds 44, 42, 43 (task 1574): landed on these",
    ("text", 10, "768x1344"): "seed 44 only (task 1603, lane yyz2-c21u08): every row inside, no new artifact by eye",
    ("text", 10, "1536x672"): "YES seeds 44, 42, 43 (task 1603, lane yyz2-c21u08): every deciding line holds on the three-seed mean (flicker text x1.026, leaves x0.992, hitch x1.032, kept_min -0.004); background row not read cleanly on the tracking shot (1 seed not measurable, 1 outside the tool's range, 1 at 1.056); read on the still-background scene sc1, seeds 42, 43, 44 (task 1630, lane yyz2-c21u08): HOLDS, bgstab ratio_own 0.992 / 1.000 / 1.003, mean 0.998 against 1.10, three valid seeds, none outside; held frames 0, no new artifact by eye; pulse has no read on either scene",
    ("text", 9, "1344x768"): "NO, never rendered (rung only with a 2879-3008-token prompt)",
    ("text", 9, "1536x672"): "NO, never rendered (rung only with a 2879-3008-token prompt)",
    ("text", 9, "768x1344"): "NO, never rendered (rung only with a 2879-3008-token prompt)",
    ("firstlast", 10, "1344x768"): "YES seeds 44, 42, 43 (task 1488): landed on these",
    ("firstlast", 15, "1344x768"): "YES seeds 44, 42, 43 (task 1488): landed on these",
    ("firstlast", 10, "1536x672"): "seed 44 only (task 1622, lane yyz2-c21u08): one MISS, not a hold (background ratio_own 1.223 against 1.10); same picture by eye",
    ("firstlast", 10, "768x1344"): "seed 44 only (task 1622, lane yyz2-c21u08): MISS, 7 rows; the background is repainted mid-clip with the rung on, not off",
    ("firstlast", 15, "1536x672"): "seed 44 only (task 1622, lane yyz2-c21u08): two MISS, not a hold (flicker text, leaves, by thousandths); same picture by eye",
    ("firstlast", 15, "768x1344"): "seed 44 only (task 1622, lane yyz2-c21u08): three MISS, not a hold; both arms cut to another scene mid-clip",
}
used = set()


def win(r):
    if not r["windows"]:
        return "-"
    return "; ".join(f"{k} for prompts of {a}-{b} tokens (off: {off})" for k, (a, b, off) in r["windows"].items())


def rendered(r):
    key = (r["kind"], r["seconds"], r["size"])
    if r["windows"]:
        used.add(key)
        return RENDERED[key]
    return "-  (no Flash rung: on = off)"


def section(kind):
    out = [
        f"{'shape':<14} {'frames':>6} {'tokens':>7} {'rung on':>8} {'rung off':>8}   {'tokens':>7} {'rung on':>8} {'rung off':>8}   Flash rung taken / rendered on against off",
        f"{'':<14} {'':>6} {'89-token prompt':>25}   {'3008-token prompt':>25}",
    ]
    for r in (r for r in rows if r["kind"] == kind):
        s, m = r["short"], r["max"]
        mark = "*" if r["windows"] else " "
        out.append(
            f"{mark}{r['seconds']:>2} s {r['size']:<9} {r['frames']:>6} {s['tokens']:>7} {s['on']:>8} {s['off']:>8}   {m['tokens']:>7} {m['on']:>8} {m['off']:>8}   "
            + (f"{win(r)} | {rendered(r)}" if r["windows"] else "-")
        )
    return out


text = [r for r in rows if r["kind"] == "text"]
fl = [r for r in rows if r["kind"] == "firstlast"]
st = [r for r in rows if r["kind"] == "start"]
assert len(text) == len(fl) == len(st) == 72
t_short = [r for r in text if r["short"]["on"] != r["short"]["off"]]
t_any = [r for r in text if r["windows"]]
fl_any = [r for r in fl if r["windows"]]
assert not any(r["windows"] for r in st)
r10 = next(r for r in text if (r["seconds"], r["size"]) == (10, "1536x672"))
r10b = next(r for r in text if (r["seconds"], r["size"]) == (10, "1344x768"))
assert r10["base"] == r10b["base"] == 73386 and r10["short"]["on"] == 73728 and r10["short"]["off"] == 76800
for size in ("1024x768", "768x1024"):
    r13 = next(r for r in text if (r["seconds"], r["size"]) == (13, size))
    assert not r13["windows"] and r13["short"]["on"] == r13["short"]["off"] == 76800 and r13["base"] == 75590
L = []
L += [
    "HyperFlow Flash on ltx-rt: the 72 served shapes against Flash's own ladder rungs (block-table floor rungs)",
    "Task 1611, 2026-12-09 02:51 EST. CPU only: no device, no model load, no clip rendered here.",
    "",
    "Code: ltx-rt a29b7b89691c78f625dd18c3b71074ef6ae9e077; the tip moved to b3c81d4fdda5 at 02:32 EST with no change in",
    "the five files read here (policy.py, packing.py, packing_ref2va.py, pipeline_minimax_h3.py,",
    "pipeline_minimax_h3_flash.py), so every row holds at both.",
    "How: tt-project/t1611/tokens1611.py runs the tree's own packing (canvas, latent counts, packed length), its 4x8",
    "ladder, select_bucket and Flash's _request_ladder / _own_rungs on a stand-in object; the model's tokenizer counts",
    "the prompt. Checked against four device log lines (`packed sequence N -> bucket R`): 109151 -> 109568 and",
    "109318 -> 109568 (15 s text), 73642 -> 73728 (10 s text), 77690 -> 77824 (10 s first + last), all 1344x768.",
    "Rows as JSON: tt-project/t1611/shapes72.json (every shape x request kind, with the start-picture rows).",
    "",
    "WHAT THE TIP HAS: four Flash rungs, in two tables (pipeline_minimax_h3_flash.py lines 32-38):",
    "  text rungs        73728 and 109568   read only by a request with no picture (from text alone)",
    "  first+last rungs  77824 and 113664   read only by a request with both a first and a last picture",
    "  A request with a start picture only (or a last picture only) reads none; reference pictures (ref2va) have no entry.",
    "  They apply only on a Blackhole 4x8 mesh on the padded-ladder path (MINIMAX_H3_DYNAMIC_LENGTH=0, as served).",
    "  A request takes the smallest rung at or above its packed length, so a rung is taken by token count and kind of",
    "  request alone, never by canvas (lines 255-262, _request_ladder; pipeline_minimax_h3.py lines 459-467 and 2236-2240).",
    "  OFF: MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load removes all four together (no key removes one alone).",
    "",
    "PROMPT LENGTH: tokens = shape's own count + prompt tokens. Short prompt: 89 tokens (the test prompt of tasks 1526,",
    f"1584, 1603). Longest: the tree refuses a prompt over {meta['tree_cap']} tokens; serving refuses one over 8000 characters",
    f"(ltx_server/config.py MAX_PROMPT_CHARS), which is about {meta['english_8000_chars']} tokens of plain English and reaches 3008 only in",
    "dense scripts (under 2.7 characters a token).",
    "",
    "ANSWERS",
    f"1. From text: {len(t_short)} of 72 shapes take a Flash rung with a short prompt, {len(t_any)} of 72 with some allowed prompt:",
    "     rung 109568 (off: 111616): 14 s at 1344x768, 1536x672, 768x1344 with any prompt (1-3008 tokens);",
    "                                15 s at the same three sizes with a prompt of 1-506 tokens.",
    "     rung 73728  (off: 76800):  10 s at 1344x768, 1536x672, 768x1344 with a prompt of 1-342 tokens;",
    "                                 9 s at the same three sizes only with a prompt of 2879-3008 tokens.",
    "   The other 60 shapes (all of 1024x768, 768x1024, 768x768, and 4-8 s, 11-13 s at the large sizes) run the same",
    "   rung on and off at every allowed prompt length.",
    "2. YES: 10 s at 1536x672 takes rung 73728. It packs to 73386 tokens + the prompt's, the same count as 10 s at",
    "   1344x768 and 768x1344 (three canvases of 1,032,192 pixels, 1008 rows a latent frame).",
    "3. NO: 13 s at 1024x768 or 768x1024 does not reach the 73728 rung: 75590 tokens + the prompt's, above 73728, so",
    "   76800 (or 82688 from 1211 prompt tokens) on and off. 12 s there tops out at 70804: rung 71168 on and off.",
    f"4. First + last: {len(fl_any)} of 72 shapes take a Flash rung: 10 s at the three large sizes with a prompt of 1-390",
    "   tokens (77824, off: 82688) and 15 s at the three large sizes with a prompt of 1-554 tokens (113664, off: 120320).",
    "5. Start picture only: 0 of 72. The rung is the same on and off for every shape and prompt length.",
    "",
    "NEVER RENDERED ON AGAINST OFF, yet taking a rung at the tip:",
    "   (text 10 s 1536x672, rung 73728, is no longer here: task 1603 rendered seeds 44, 42, 43 on lane yyz2-c21u08; every deciding line",
    "    holds on the three-seed mean. Its background row, not read cleanly on the tracking shot, holds on the still-background scene sc1",
    "    (task 1630, seeds 42, 43, 44: ratio_own mean 0.998 against 1.10, three valid seeds, none outside).)",
    "   (text 10 s 768x1344, rung 73728, is no longer here: task 1603 rendered one seed-44 pair on lane yyz2-c21u08, every row inside.)",
    "   text         9 s 1344x768, 1536x672, 768x1344 (rung 73728) only with a prompt of 2879-3008 tokens: no pair.",
    "   (first+last 10 s and 15 s at 1536x672 and 768x1344, rungs 77824 and 113664, are no longer here: task 1622 rendered one seed-44",
    "    pair each on lane yyz2-c21u08 (table firstlast-rung-shapes/TABLE.txt). None holds on every written line. 10 s 768x1344 is a",
    "    visible MISS: with the rung on the background is repainted mid-clip (kept_min 0.634 off, 0.212 on), off keeps it. 10 s 1536x672:",
    "    one row outside (background ratio_own 1.223 against 1.10), same picture by eye. 15 s 1536x672: flicker text and leaves outside by",
    "    0.007 and 0.013, same picture by eye; both arms darken about 37 grey levels. 15 s 768x1344: three rows outside, but both arms cut",
    "    to another scene mid-clip. Seeds 42 and 43 were not rendered at any of the four.)",
    "THREE SEEDS, by task 1603 (rung 109568; table text-rung-shapes/TABLE.txt section 6): 15 s 1536x672 holds; one miss each, none",
    "   a hold: 14 s 1344x768 (kept_min), 14 s 768x1344 (kept_min), 15 s 768x1344 (flicker leaves; beyond 3 times the dense spread when the",
    "   whole on-off difference is counted, within it when only the part past the line is). Decision of 04:02 EST 12-09: the rung stays on for all",
    "   four shapes, no code change; the three misses stay misses in the table.",
    "   14 s 1536x672: seed 44 only, every row inside.",
    "THREE SEEDS, landed on them: text 15 s 1344x768 (109568), text 10 s 1344x768 (73728), first + last 10 s and 15 s",
    "   1344x768 (77824, 113664).",
    "",
    "A. REQUESTS FROM TEXT, all 72 shapes (* = takes a Flash rung at some allowed prompt length)",
]
L += section("text")
L += ["", "B. FIRST + LAST PICTURE REQUESTS, all 72 shapes (tokens include 2 picture blocks in the prompt and 2 latent blocks)"]
L += section("firstlast")
L += [
    "",
    "C. START PICTURE ONLY: no Flash rung for any of the 72 shapes at any prompt length (rows in shapes72.json).",
    "",
    "Renders on record were read from: task 1488 (first + last rungs), tasks 1526 and 1560 (109568 at 15 s 1344x768),",
    "task 1574 (73728 at 10 s 1344x768), task 1584 (/home/smarton/fasth3/private/flash/text-rung-shapes/TABLE.txt),",
    "task 1603 (tt-project/t1603/chain1603.results and chain1603p.results at 02:51 EST), task 1630 (TABLE.txt section 6, part 2:",
    "the sc1 pairs at 10 s 1536x672, 06:45 EST 12-09), task 1622 (/home/smarton/fasth3/private/flash/firstlast-rung-shapes/TABLE.txt,",
    "first + last rungs at 1536x672 and 768x1344, 07:50 EST 12-09).",
]
assert used == set(RENDERED), set(RENDERED) ^ used
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
tmp = out.with_suffix(".tmp")
tmp.write_text("\n".join(L) + "\n")
tmp.rename(out)
print(len(L), "lines;", "text short", len(t_short), "text any", len(t_any), "first+last", len(fl_any))
