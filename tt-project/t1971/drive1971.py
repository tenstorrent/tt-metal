# Task 1971 box driver: ErosMax fast (v1t), 1344x768, serving's 2048-row ladder, the long prompt. One process runs
# the cells of the job T1971_JOB names (j1..j8, JOBS below), in order; a cell whose done-<cell> file is in the output
# root is skipped, so a job that was cut is sent again under the same job name.
# A cell is one request serving sends: length, recipe (RECIPES: small forwards + learned upscale + full forwards),
# pictures (req: fl first + last, st start only, tx none) and the request env serving sends for it (request_env).
#   pair cell:   MINIMAX_H3_LCM_DEVICE_STEP=1 (side `on`) against the switch unset (side `off`), both in this process
#                on the same pictures and noise per seed. Two blocks, off then on, fasth3_ab.plan()'s order.
#   single cell: one block (job j1's two Euler 4-forward blocks).
# A block's first clip is untimed; a process's first block has T1971_WARM0 (2) untimed clips, as fasth3_ab.plan()
# gives: fasth3_ab's table leaves out a process's first two clips. Each untimed clip starts with the pipeline's kept
# prompt and picture encodes forgotten (_forget): without that the `on` block of a pair, which repeats the `off`
# block's pictures, would skip the picture encode (0.25 s a clip in task 1965's rows) and `off` would not. So in every
# block the last untimed clip is the first sight of its prompt and the timed clips follow it the same way on both
# sides: with pictures in the prompt (PK=1, fl and st) every clip encodes; a text-only prompt (PK=0, tx) is encoded
# and read back in the first timed clip and uploaded from the second on (sections_s["encoder"] shows which).
# Rows: rows.jsonl (row: load | clip | cell | cut | done | failed), every row as it happens. clips.jsonl: the clip
# rows of the cells that ended, for `fasth3_ab.py table clips.jsonl` (field `arm` is the block, `kind` warm | timed).
# Exports (round 1's timed clips of a cell with export on, T1971_EXPORT=1): clip-, ykeys-, audio-<block>-s<seed>.
# No device: `python drive1971.py plan [job ...]` prints each job's blocks, clips, AdaLN rows and rough seconds.
import hashlib
import json
import os
import re
import signal
import socket
import sys
import time
import traceback
from glob import glob
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fasth3_ab  # noqa: E402

PLAN = __name__ == "__main__"  # the plan printout imports neither ttnn nor torch
if not PLAN:
    import numpy as np
    import pytest
    import torch
    from loguru import logger
    from PIL import Image, ImageChops

    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pme
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
    from models.tt_dit.utils.test import ring_params
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ.get("T1971_ROOT") or ".")
IN = Path(os.environ.get("T1971_IN") or ".")
JOB = os.environ.get("T1971_JOB", "")
LABEL = os.environ.get("T1971_LABEL", JOB)
TAG = os.environ.get("TT_DEVICE_MCP_JOB_TAG", "nojob").split("-")[0]
DEADLINE = float(os.environ.get("T1971_DEADLINE") or 0)
FIRST_S = float(os.environ.get("T1971_FIRST_S") or 60)
EXPORT = os.environ.get("T1971_EXPORT", "1") == "1"
WARM0 = int(os.environ.get("T1971_WARM0") or 2)
SEEDS = (42, 43, 44)
H, W = 768, 1344
K = "MINIMAX_H3_"
DEVICE_STEP = K + "LCM_DEVICE_STEP"  # pme._LCM_DEVICE_STEP_ENV, checked at load
DENSE = {"H3_SOL_DENSE_JOB": "1"}  # serving: a text job of 8 forwards longer than 6 s (h3.py:578-587, 950-951)
# sampler, forwards [small, full] (one AdaLN schedule a stage), the pipeline's num_inference_steps as serving passes
# it, and a steady 10 s clip's rough seconds
RECIPES = {
    "e31": {"sampler": "euler", "stages": [3, 1], "steps": 4, "clip_s": 6.5},
    "l83": {"sampler": "lcm", "stages": [8, 3], "steps": 9, "clip_s": 14.0},
    "l43": {"sampler": "lcm", "stages": [4, 3], "steps": 5, "clip_s": 11.5},
    # update 09:04 PST 12-16 (web default forwards): fewer forwards beside 8 + 3, steps = small + 1 as for l83 and l43
    "l62": {"sampler": "lcm", "stages": [6, 2], "steps": 7, "clip_s": 11.0},
    "l42": {"sampler": "lcm", "stages": [4, 2], "steps": 5, "clip_s": 9.5},
    # a stream's text clip today: one pass of 4 at full size, the worker's sampler (Euler); serving sends
    # LOWRES_STEPS=0 (LOWRES_OFF_CELLS, h3.py:367, 945) and steps = forwards + 1 (job_steps, h3.py:575)
    "p4": {"sampler": None, "stages": [0, 4], "steps": 5, "clip_s": 10.5},
}
LOAD_S, COLD_S, EXPORT_S = 60, 35, 2  # rough seconds: the load, a shape's first clip in a process, one export
# A box whose kernel cache has not run a block yet (the lane on yyz2-c21u08: 136 s against 6 s for a first clip):
# T1971_COLD1_S more seconds are counted for a cell's first block's first clip there, half of it for a later block's,
# until that block's first clip has ended once on the box (file warm-<block> in the output folder). 0 (blx04): off.
COLD1_S = float(os.environ.get("T1971_COLD1_S") or 0)
# T1971_COLD1_PLAN_S: what the cut before a cell counts instead (job 332 of 16:00 PST 12-16: the 10 s 8 + 3 shape was
# warm on the lane, its first clip ended 38 s after the load, and the 130 s count sent the next cell to a job of its
# own). The check before a block's first clip keeps COLD1_S, so a block that is really cold is never started late.
COLD1_PLAN_S = float(os.environ.get("T1971_COLD1_PLAN_S") or COLD1_S)
KEEP = (
    "packed sequence",
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "adaLN",
    "program cache misses",
    "text-only prompt",
    "encode reused",
    "is ignored",
    "does not run",
)
UPSCALE = re.compile(r"learned latent upscale to \d+x\d+: ([\d.]+)s")
TAIL = (
    " The room behind her stays exactly as it is: the shelf with plush toys and figurines keeps every item in place,"
    " the string lights glow steadily without flickering, the posters on the wall stay sharp and readable, and the"
    " pastel bedding and pillows do not move. Her hair falls naturally over her shoulders and sways only slightly as"
    " she moves; individual strands stay crisp. Her oversized hoodie keeps its soft fabric texture and its folds"
    " follow her arms. Her face keeps the same features throughout: the same eyes, the same smile, natural skin"
    " texture with soft indoor lighting from the monitor in front of her and warm light from the lamps behind."
    " The camera does not move, zoom or refocus. Colors stay constant from the first frame to the last, with no"
    " brightness shifts, no added saturation and no flashes. Motion is smooth and natural at normal speed."
)


# ---- the jobs ----------------------------------------------------------------------------------------------------
def frames_for(seconds):
    """Serving's frames_for_length (ltx_server/h3.py:1501): 24 fps, snapped up to 17n + 5."""
    n = 24 * seconds
    while n % 17 != 5:
        n += 1
    return n


assert [frames_for(s) for s in (5, 6, 10, 15)] == [124, 158, 243, 362]


ABA = ("off", "on", "off2")  # both orders in one job (steer 08:42 PST 12-16): on beside the off block before and after it


def _cell(name, seconds, recipe, req, pk, pair=True, rounds=1, export=True, extra=None, sides=("off", "on"), seeds=None):
    """pk: MINIMAX_H3_PROMPT_KEYFRAMES as serving's request_env sends it for mode h3-10eros-max (h3.py:949)."""
    return {
        "name": name,
        "seconds": seconds,
        "frames": frames_for(seconds),
        "recipe": recipe,
        "req": req,
        "pk": pk,
        "pair": pair,
        "rounds": rounds,
        "export": export,
        "sides": tuple(sides),
        "seeds": tuple(seeds or SEEDS),
        "extra": dict(extra or {}),
    }


NINE = (42, 43, 44, 45, 46, 47, 48, 49, 50)
JOBS = {
    "j1": [
        _cell("es10", 10, "e31", "fl", "0", pair=False, rounds=2, export=False),  # a stream's clip
        # order 6616: a stream's text clip, today's one pass of 4 beside 3 + 1 Euler, the same seeds
        _cell("tsp4", 10, "p4", "tx", "1", pair=False),
        _cell("ts31", 10, "e31", "tx", "1", pair=False),
        _cell("fl10", 10, "l83", "fl", "1"),
        _cell("fl10b", 10, "l83", "fl", "1", export=False),  # fl10's second round of seconds, if the job has room
    ],
    "j2": [
        _cell("st10", 10, "l83", "st", "0"),
        _cell("tx10", 10, "l83", "tx", "1", extra=DENSE),
        _cell("ef10", 10, "e31", "fl", "1", pair=False, export=False),  # quality 'fast'
    ],
    "j3": [
        _cell("fl5", 5, "l83", "fl", "1", sides=ABA),
        _cell("st5", 5, "l83", "st", "0", sides=ABA),
        _cell("tx5", 5, "l83", "tx", "1", sides=ABA),
    ],
    # j4, j5 (09:35 PST 12-16): off then on, not ABA (ABA did not fit 600 s, and a process that begins with the
    # switch on is what counts as the other order: jobs j9-j12, seconds only)
    "j4": [
        _cell("fl6", 6, "l83", "fl", "1"),
        _cell("st6", 6, "l83", "st", "0"),
        _cell("fl5p4", 5, "l43", "fl", "1"),
        _cell("st5p4", 5, "l43", "st", "1"),
    ],
    # 4 forwards (the picker's 4): serving sends keyframes on for every kind (its text-only sizes list 8 only)
    "j5": [
        _cell("fl10p4", 10, "l43", "fl", "1"),
        _cell("st10p4", 10, "l43", "st", "1"),
        _cell("tx10p4", 10, "l43", "tx", "1"),
    ],
    # j2 (job 072) ran st10 and tx10 switch off first: the same two cells switch on first, seconds only
    "j6": [
        _cell("st10r", 10, "l83", "st", "0", export=False, sides=("on", "off")),
        _cell("tx10r", 10, "l83", "tx", "1", export=False, extra=DENSE, sides=("on", "off")),
    ],
    # j1 (job 067) ran fl10, the web default, switch off first: the same cell switch on first, seconds only
    "j7": [
        _cell("fl10r", 10, "l83", "fl", "1", export=False, sides=("on", "off")),
    ],
    # web default forwards: 6 + 2 and 4 + 2 LCM, switch off, fl10's seeds, noise and pictures (its off arm is the
    # 8 + 3 these are read against: job 067)
    "j8": [
        _cell("w62a", 10, "l62", "fl", "1", pair=False),
        _cell("w42a", 10, "l42", "fl", "1", pair=False),
    ],
    # the other order (a process that begins with the switch on), seconds only: j3's cells and the 5 s picker-4 cells
    "j9": [
        _cell("fl5r", 5, "l83", "fl", "1", export=False, sides=("on", "off")),
        _cell("st5r", 5, "l83", "st", "0", export=False, sides=("on", "off")),
        _cell("tx5r", 5, "l83", "tx", "1", export=False, sides=("on", "off")),
        _cell("fl5p4r", 5, "l43", "fl", "1", export=False, sides=("on", "off")),
        _cell("st5p4r", 5, "l43", "st", "1", export=False, sides=("on", "off")),
    ],
    "j10": [
        _cell("fl10p4r", 10, "l43", "fl", "1", export=False, sides=("on", "off")),
        _cell("st10p4r", 10, "l43", "st", "1", export=False, sides=("on", "off")),
        _cell("tx10p4r", 10, "l43", "tx", "1", export=False, sides=("on", "off")),
    ],
    # 15 s first + last (off then on, exported) and the 6 s cells' other order
    "j11": [
        _cell("fl15", 15, "l83", "fl", "1"),
        _cell("fl6r", 6, "l83", "fl", "1", export=False, sides=("on", "off")),
    ],
    "j12": [
        _cell("fl15r", 15, "l83", "fl", "1", export=False, sides=("on", "off")),
        _cell("st6r", 6, "l83", "st", "0", export=False, sides=("on", "off")),
    ],
    # update of 09:47 PST: fl5's background line on nine seeds; seeds 45-50 here, 42-44 are j3's fl5
    "j13": [_cell("fl5n", 5, "l83", "fl", "1", seeds=(45, 46, 47, 48, 49, 50))],
    # update of 11:03 PST: st5p4, st10p4 and tx10p4 on nine seeds; seeds 45-50 here, 42-44 are j4's and j5's
    "j14": [
        _cell("st5p4n", 5, "l43", "st", "1", seeds=(45, 46, 47, 48, 49, 50)),
        _cell("st10p4n", 10, "l43", "st", "1", seeds=(45, 46, 47, 48, 49, 50)),
        _cell("tx10p4n", 10, "l43", "tx", "1", seeds=(45, 46, 47, 48, 49, 50)),
        # order of 11:13 PST (message id 6722): fl6 at seeds 45-50, added before j14's second try was sent
        _cell("fl6n", 6, "l83", "fl", "1", seeds=(45, 46, 47, 48, 49, 50)),
    ],
    # fall-back, only if j14's second try did not render fl6n: fl6n, and fl5p4n with it (update of 11:22 PST)
    "j15": [
        _cell("fl6n", 6, "l83", "fl", "1", seeds=(45, 46, 47, 48, 49, 50)),
        _cell("fl5p4n", 5, "l43", "fl", "1", seeds=(45, 46, 47, 48, 49, 50)),
    ],
    # update of 11:22 PST: fl5p4 at seeds 45-50, the job right behind j14 when j14 rendered fl6n
    "j16": [_cell("fl5p4n", 5, "l43", "fl", "1", seeds=(45, 46, 47, 48, 49, 50))],
    # update of 12:42 PST (follow-up 24108): the sound rows again on the head with task 1990's second-pass sound for
    # the web default 8 + 3: the default-on cells, the two 8 + 3 cells whose landing waits (st6, fl15) and fl6 (its seeds 44, 49, 50: lamp
    # and loudness), off then on.
    # On that head the table turns these cells on, so the off arm sends the switch as 0 (OFF_ZERO).
    "j17": [
        _cell("st6s", 6, "l83", "st", "0"),
        _cell("fl15s", 15, "l83", "fl", "1"),
        _cell("fl10s", 10, "l83", "fl", "1"),
        # update of 13:18 PST (message id 6788): fl6's loudness on all nine seeds, the only line still open on that cell
        _cell("fl6s", 6, "l83", "fl", "1", seeds=NINE),
        _cell("st10s", 10, "l83", "st", "0"),
        _cell("tx10s", 10, "l83", "tx", "1", extra=DENSE),
        _cell("st5s", 5, "l83", "st", "0"),
        _cell("tx5s", 5, "l83", "tx", "1"),
    ],
    # update of 13:02 PST: the loudness lines of the picker cells (4 + 3) again on the head with task 1990's second-pass
    # sound for 4 + 3 (8f14ca6224ce), off then on: j18 the cell whose landing waits (fl10p4), j19 the four cells that
    # went to nine seeds, on all nine.
    "j18": [_cell("fl10p4s", 10, "l43", "fl", "1")],
    "j19": [
        _cell("fl5p4s", 5, "l43", "fl", "1", seeds=NINE),
        _cell("st5p4s", 5, "l43", "st", "1", seeds=NINE),
        _cell("st10p4s", 10, "l43", "st", "1", seeds=NINE),
        _cell("tx10p4s", 10, "l43", "tx", "1", seeds=NINE),
    ],
    # updates of 16:03 and 16:08 PST (review task 2017; message ids 6722, 6880): six more seeds on the two seed-43
    # lines of the cells that went on by default (fl10p4's still-quarter flicker, st6's hair share at frame 120).
    # The on arm leaves the switch unset (ON_UNSET: the tree's own table turns the cell on), the off arm sends 0.
    "j20": [
        _cell("fl10p4x", 10, "l43", "fl", "1", seeds=(45, 46, 47, 48, 49, 50)),
        _cell("st6x", 6, "l83", "st", "0", seeds=(45, 46, 47, 48, 49, 50)),
    ],
    # 16:40 PST: tx10's loudness line missed on seed 44 in the sound re-read (-1.90 LU, 1.9 times the bar): six more
    # seeds of that cell for its sound, the switch unset against 0 as in j20.
    "j21": [_cell("tx10x", 10, "l83", "tx", "1", extra=DENSE, seeds=(45, 46, 47, 48, 49, 50))],
}
OFF_ZERO = JOB in ("j17", "j18", "j19", "j20", "j21")  # the off arm sets the switch to 0, the off switch of the default-on table
ON_UNSET = JOB in ("j20", "j21")  # the on arm is the tree's default: the switch stays unset


def request_env(cell):
    r = RECIPES[cell["recipe"]]
    if r["sampler"] is None:  # one pass: no two-pass keys, the worker's sampler
        return {K + "PROMPT_KEYFRAMES": cell["pk"], K + "LOWRES_STEPS": "0", **cell["extra"]}
    return {
        K + "PROMPT_KEYFRAMES": cell["pk"],
        K + "SAMPLER": r["sampler"],
        K + "LOWRES_SCALE": "2/3",
        K + "LOWRES_UPSCALE": "learned",
        K + "LOWRES_STEPS": str(r["stages"][0]),
        K + "REFINE_STEPS": str(r["stages"][1]),
        **cell["extra"],
    }


REQUEST_KEYS = tuple(request_env(JOBS["j2"][1])) + (DEVICE_STEP,)  # every key a request sets: unset before each clip


def shape_of(cell):
    return (cell["frames"], cell["req"], cell["recipe"])


def order(cell, first):
    """The cell's clips, fasth3_ab.plan()'s order: each block behind one untimed clip, WARM0 at a process's start.
    A timed clip's pictures are its round's and seed's, the same in both blocks of a pair; an untimed clip has
    pictures of its own."""
    blocks = [f"{cell['name']}-{s}" for s in cell["sides"]] if cell["pair"] else [cell["name"]]
    stages = RECIPES[cell["recipe"]]["stages"]
    out, timed_in = [], {}
    for clip in fasth3_ab.plan({b: stages for b in blocks}, cell["seeds"], reps=cell["rounds"])[
        0 if first and WARM0 > 1 else 1 :
    ]:
        timed = clip["kind"] == "timed"
        timed_in[clip["arm"]] = timed_in.get(clip["arm"], 0) + timed
        rnd = (timed_in[clip["arm"]] - 1) // len(cell["seeds"]) + 1 if timed else 0
        out.append(
            {
                **clip,
                "side": clip["arm"].rsplit("-", 1)[1] if cell["pair"] else "one",
                "round": rnd,
                "shift": 10 * rnd + clip["seed"] - 41 if timed else 100 + len(out),
                "export": bool(timed and rnd == 1 and cell["export"] and EXPORT and not clip["arm"].endswith("2")),
            }
        )
    return out


def clip_s(cell):
    return RECIPES[cell["recipe"]]["clip_s"] * cell["frames"] / 243


def cell_s(cell, first, shapes):
    """Rough seconds of a cell in a process that has run `shapes`."""
    clips = order(cell, first)
    cold = (0 if shape_of(cell) in shapes else COLD_S) + sum(cold1(cell, b, COLD1_PLAN_S) for b in {c["arm"] for c in clips})
    return len(clips) * clip_s(cell) + cold + EXPORT_S * sum(c["export"] for c in clips)


def cold1(cell, block, count=None):
    """Seconds more for a block's first clip on a box that has not run the block yet (COLD1_S above; `count`: the
    cut before a cell passes COLD1_PLAN_S)."""
    count = COLD1_S if count is None else count
    if not count or (ROOT / f"warm-{block}").exists():
        return 0
    return count if block in (cell["name"], f"{cell['name']}-{cell['sides'][0]}") else count / 2


def cell_need(cell, shapes):
    """Seconds a cell that does not open its process must have left to start."""
    return 1.15 * cell_s(cell, False, shapes) + 15


def tries(cells, budget):
    """[(cells, rough seconds)] a try: what the cut before a cell (cell_need) leaves each job of `budget` s."""
    out, todo = [], list(cells)
    while todo:
        t, shapes, ran = LOAD_S, set(), []
        while todo and not (ran and t + cell_need(todo[0], shapes) > budget - 30):
            t += cell_s(todo[0], not ran, shapes)
            shapes.add(shape_of(todo[0]))
            ran.append(todo.pop(0)["name"])
        out.append((ran, round(t)))
    return out


def plan_text(job, budget=570):
    cells = JOBS[job]
    lines, counts = [], {"warm": 0, "timed": 0, "export": 0}
    for i, cell in enumerate(cells):
        clips, stages = order(cell, i == 0), RECIPES[cell["recipe"]]["stages"]
        blocks = {}
        for c in clips:
            blocks.setdefault(c["arm"], {"warm": 0, "timed": 0, "export": 0})
            blocks[c["arm"]][c["kind"]] += 1
            blocks[c["arm"]]["export"] += c["export"]
            counts[c["kind"]] += 1
            counts["export"] += c["export"]
        env = request_env(cell)
        sent = "PK=%s%s" % (cell["pk"], "".join(" %s=%s" % kv for kv in cell["extra"].items()))
        lines.append(
            "  %-7s %s %s %2d s %3d frames %s %s, %d forwards (%d rows + %d rows), about %.0f s"
            % (
                cell["name"],
                cell["recipe"],
                cell["req"],
                cell["seconds"],
                cell["frames"],
                env.get(K + "SAMPLER", "euler-worker"),
                sent,
                sum(stages),
                9 * stages[0],
                9 * stages[1],
                cell_s(cell, i == 0, {shape_of(c) for c in cells[:i]}),
            )
        )
        for name, n in blocks.items():
            lines.append(
                "    block %-11s %d untimed + %d timed, %d exported" % (name, n["warm"], n["timed"], n["export"])
            )
    rows = {r: 9 * sum(RECIPES[r]["stages"]) for r in dict.fromkeys(c["recipe"] for c in cells)}
    most = sum(rows[r] for r, _ in {(c["recipe"], c["frames"]) for c in cells})
    got = tries(cells, budget)
    total = LOAD_S + sum(cell_s(c, i == 0, {shape_of(x) for x in cells[:i]}) for i, c in enumerate(cells))
    head = (
        "%s: %d cells, %d clips (%d untimed, %d timed, %d exported), about %d s in one process; %d job(s) of %d s"
        % (
            job,
            len(cells),
            counts["warm"] + counts["timed"],
            counts["warm"],
            counts["timed"],
            counts["export"],
            total,
            len(got),
            budget,
        )
    )
    tail = "  AdaLN rows (9 a step, one schedule a stage; the two sides of a pair share them): %s; %d together" % (
        ", ".join("%s %d" % kv for kv in rows.items()),
        sum(rows.values()),
    )
    if most != sum(rows.values()):
        tail += ", at most %d if each length has rows of its own" % most
    if most > fasth3_ab.TABLE_ROWS:
        tail += "; over the tables' %d: a block's untimed first clip pays the write" % fasth3_ab.TABLE_ROWS
    split = "  jobs: " + "; ".join("%s about %d s" % (" ".join(ran), t) for ran, t in got)
    return "\n".join([head] + lines + [tail, split])


# ---- rows --------------------------------------------------------------------------------------------------------
def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "label": LABEL, "job": TAG, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1971 ROW " + json.dumps(row)[:1200])
    return row


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def _host():
    clk = []
    for p in sorted(glob("/sys/class/tenstorrent/*/tt_aiclk")):
        try:
            clk.append(int(Path(p).read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return {**fasth3_ab.host_state(), "aiclk": [min(clk), max(clk)] if clk else None}


def _serve_ladder(pipeline):
    # what serving does after its load: 2048-row steps between the tree's buckets (untraced denoise only)
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length, "not serving's form"
    assert not step % (pipeline.sp_factor * 32)
    top = min(131072, ladder[-1])
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | set(range(step * -(-ladder[0] // step), top + 1, step))))
    return list(pipeline.bucket_ladder)


def _forget(pipeline):
    """Before each untimed clip: as a process that has seen no request, no kept prompt encode, no kept picture rows.
    After a block's last untimed clip the pipeline reuses as serving's does (a repeated text-only prompt uploads
    from its third run), the same on both sides of a pair whichever block opens the process."""
    pipeline._prompt_reuse.clear()
    pipeline._keyframe_reuse.clear()


def _side(name):
    """off (and a single block): the switch unset (j17 to j20: 0), the host LCM step. on: MINIMAX_H3_LCM_DEVICE_STEP=1
    (j20: unset, so the tree's default-on table decides)."""
    os.environ.pop(DEVICE_STEP, None)
    if name == "on":
        if not ON_UNSET:
            os.environ[DEVICE_STEP] = "1"
    elif OFF_ZERO:
        os.environ[DEVICE_STEP] = "0"


# ---- clips -------------------------------------------------------------------------------------------------------
def _clip(pipeline, prompt, pictures, cell, clip):
    recipe = RECIPES[cell["recipe"]]
    env = request_env(cell)
    for key in REQUEST_KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    _side(clip["side"])
    sent = {k: os.environ[k] for k in REQUEST_KEYS if k in os.environ}
    lines, sections, opened, step_end = [], {}, {}, []

    def sink(message):
        text = message.record["message"]
        if len(lines) < 80 and (fasth3_ab.keep(text) or any(k in text for k in KEEP)):
            lines.append(text[:300])

    def on_event(ev):
        now, kind = time.perf_counter(), type(ev).__name__
        if kind == "SectionStart":
            opened[ev.name] = now
        elif kind == "SectionEnd":
            sections[ev.name] = round(sections.get(ev.name, 0.0) + now - opened.pop(ev.name, now), 3)
        elif kind == "DenoiseStep":
            step_end.append(round(now - opened.get("denoising", now), 3))

    given = {}
    if cell["req"] in ("fl", "st"):
        given["image"] = pictures[0]
    if cell["req"] == "fl":
        given["last_image"] = pictures[1]
    before = _host()
    handle = logger.add(sink, level="INFO")
    on_device = []  # what the tree's own lookup said for this clip's LCM steps (empty: it was not asked)
    lookup = getattr(pme, "lcm_device_step", None)

    def spy(*args, **kwargs):
        said = lookup(*args, **kwargs)
        on_device.append(bool(said))
        return said

    if lookup is not None:
        pme.lcm_device_step = spy
    try:
        t0 = time.perf_counter()
        result = pipeline(
            prompt,
            seed=clip["seed"],
            num_inference_steps=recipe["steps"],
            num_frames=cell["frames"],
            height=H,
            width=W,
            on_event=on_event,
            **given,
        )
        wall = time.perf_counter() - t0
    finally:
        logger.remove(handle)
        if lookup is not None:
            pme.lcm_device_step = lookup
    frames = np.asarray(result.video)
    audio = result.audio[0]
    audio = audio.detach().cpu().float().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    seq = getattr(pipeline, "last_seq_len", None)
    phase = {}
    for m in filter(None, map(fasth3_ab.PHASE.search, lines)):
        phase[m.group(1)] = round(phase.get(m.group(1), 0.0) + float(m.group(2)), 3)
    upscale = [float(m.group(1)) for m in filter(None, map(UPSCALE.search, lines))]
    row = {
        "row": "clip",
        "cell": cell["name"],
        "arm": clip["arm"],
        "side": clip["side"],
        "kind": clip["kind"],
        "recipe": cell["recipe"],
        "req": cell["req"],
        "seconds": cell["seconds"],
        "frames": cell["frames"],
        "seed": clip["seed"],
        "round": clip["round"],
        "shift": clip["shift"],
        "env": sent,
        "lcm_on_device": on_device,
        "num_inference_steps": recipe["steps"],
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "stage_steps": recipe["stages"],
        "upscale_s": round(sum(upscale), 3) if upscale else None,
        "decode_device_s": phase.get("device (dispatch)"),
        "decode_join_s": phase.get("blend"),
        "video_shape": list(frames.shape),
        "sha": _sha(frames),
        "audio_sha": _sha(audio),
        "seq": [int(seq.logical), int(seq.padded)] if seq is not None else None,
        "misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
        "before": before,
        "log": lines,
        **_host(),
    }
    return frames, audio, result, row


def keys_at(frames):
    """The frames kept as luma: the start (a picture's frame in fl and st), three early ones, 10 s and the last
    (the last picture's frame in fl). The same list for a text clip, where they are just samples."""
    return sorted({k for k in (0, 8, 24, 120, 242, frames - 1) if k < frames})


def _export(result, frames, audio, tag):
    keys = keys_at(frames.shape[0])
    np.save(ROOT / f"ykeys-{tag}.npy", np.ascontiguousarray(frames[keys, :H, :]))
    np.save(ROOT / f"audio-{tag}.npy", audio)
    part = ROOT / f"clip-{tag}.part.mp4"
    export_video_audio_yuv(
        np.ascontiguousarray(frames),
        str(part),
        fps=24,
        audio=Audio(waveform=result.audio[0], sampling_rate=int(result.sampling_rate)),
    )
    part.rename(ROOT / f"clip-{tag}.mp4")
    return keys


def _pictures(picture, n):
    return ImageChops.offset(picture, 16 * n, 0), ImageChops.offset(picture, 16 * n + 8, 0)


def _left():
    return DEADLINE - time.time() if DEADLINE else 1e9


def _stop(need, done, before):
    why = "stop file" if (ROOT / "stop").exists() else ("deadline" if _left() < need else "")
    if why:
        _append(
            {
                "row": "cut",
                "why": why,
                "left_s": round(_left(), 1),
                "need_s": round(need, 1),
                "clips": done,
                "before": before,
            }
        )
    return bool(why)


def _run_cell(pipeline, prompt, picture, cell, first, n0, shapes):
    """The cell's clip rows, or None when it was cut (its rows so far stay in rows.jsonl; the cell runs again)."""
    rows = []
    for clip in order(cell, first):
        n = n0 + len(rows)
        rough = clip_s(cell) + (0 if shape_of(cell) in shapes else COLD_S) + (EXPORT_S if clip["export"] else 0)
        rough += cold1(cell, clip["arm"]) if clip["kind"] == "warm" else 0
        if _stop(max(FIRST_S if n == 0 else 25, 1.25 * rough + 10), n, clip["arm"]):
            return None
        if clip["kind"] == "warm":
            _forget(pipeline)
        frames, audio, result, row = _clip(pipeline, prompt, _pictures(picture, clip["shift"]), cell, clip)
        shapes.add(shape_of(cell))
        if COLD1_S:
            (ROOT / f"warm-{clip['arm']}").touch()
        row["n"] = n
        if clip["export"]:
            t = time.perf_counter()
            row["ykeys_at"] = _export(result, frames, audio, f"{clip['arm']}-s{clip['seed']}")
            row["export_s"] = round(time.perf_counter() - t, 3)
        rows.append(_append(row))
        del frames, audio, result
    return rows


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cells = JOBS[JOB]
    todo = [c for c in cells if not (ROOT / f"done-{c['name']}").exists()]
    if todo:
        parts = ("transformer", "text_encoder", "vae", "audio_vae")
        pipeline = pme.MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir(*parts),
            task="t2va",
            vae_output_type="yuv420",
            warmup=False,
        )
        pipeline._prepare_transformer()
        ladder = _serve_ladder(pipeline)
        named = getattr(pme, "_LCM_DEVICE_STEP_ENV", None)  # later heads keep the name in policy.py
        if named is None:
            from models.tt_dit.pipelines.minimax_h3 import policy

            named = policy.LCM_DEVICE_STEP_ENV
        assert named == DEVICE_STEP, named
        from models.tt_dit.pipelines.minimax_h3 import policy as _pol

        refine_sound = {k: [list(r) for r in v] for k, v in getattr(_pol, "REFINE_SOUND_ON", {}).items()}
        assert isinstance(pipeline._prompt_reuse, dict) and isinstance(pipeline._keyframe_reuse, dict)
        prompt = (IN / "prompt.txt").read_text().strip() + TAIL
        picture = Image.open(IN / "home.png").convert("RGB")
        assert picture.size == (W, H), picture.size
        _append(
            {
                "row": "load",
                "cells": [c["name"] for c in todo],
                "skipped": [c["name"] for c in cells if c not in todo],
                "ladder_near": [r for r in ladder if 75000 <= r <= 84000],
                "ladder_len": len(ladder),
                "refine_sound": refine_sound,  # the recipes whose refine pass gives the sound on this tree
                "load_s": round(time.perf_counter() - t0, 2),
                "host": socket.gethostname(),
                "torch_threads": torch.get_num_threads(),
                **_host(),
            }
        )
    n, shapes = 0, set()
    for i, cell in enumerate(todo):
        if i and _stop(cell_need(cell, shapes), n, cell["name"]):
            return
        t = time.perf_counter()
        rows = _run_cell(pipeline, prompt, picture, cell, i == 0, n, shapes)
        _side("off")
        if rows is None:
            return
        n += len(rows)
        with open(ROOT / "clips.jsonl", "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        (ROOT / f"done-{cell['name']}").touch()
        _append({"row": "cell", "cell": cell["name"], "clips": len(rows), "cell_s": round(time.perf_counter() - t, 2)})
    (ROOT / "done").touch()
    _append({"row": "done", "total_s": round(time.perf_counter() - t0, 2), **_host()})


if PLAN:
    if sys.argv[1:2] != ["plan"] or any(j not in JOBS for j in sys.argv[2:]):
        sys.exit("usage: python drive1971.py plan [%s ...]" % " | ".join(JOBS))
    print("\n".join(plan_text(j) for j in sys.argv[2:] or JOBS))
else:
    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]

    @pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
    def test_t1971(mesh_device):
        signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
        try:
            _run(mesh_device)
        except Exception:
            _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
            logger.error("T1971 FAILED\n" + traceback.format_exc()[-3000:])
            (ROOT / "failed").touch()
            raise
