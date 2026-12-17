# Task 2062 box driver: ErosMax fast (v1t), 1344x768, serving's 2048-row ladder, the long prompt. One process runs
# the cells of the job T2062_JOB names (JOBS below) whose part is T2062_PART, in order; a cell whose done-<cell> file
# is in the output root is skipped, so a job that was cut is sent again under the same job name.
# Copied from task 2055's driver (drive2055.py, itself task 2040's drive2040.py): only the recipes e41 and e51, the
# jobs and the sound hook's row names changed. Task 2062's arms, all on the first + last 10 s clip of tasks 2040 and
# 2055 (same pictures, prompt and noise per seed), each a single block with request keys only, on the serve-line tree:
#   srv      the web default as served: 8 small + 3 full, LCM (the tree's table turns the device LCM step on; the
#            refine pass gives the sound). The left side of the pairs, rendered on this box.
#   fast31a  the Fast checkbox as served: 3 small + 1 full, Euler (the tree's tables: the refine pass gives the sound,
#            colour const on). The same-job reference of the seconds.
#   e41      4 small + 1 full, Euler, with MINIMAX_H3_REFINE_COLOR=const and the refine pass's sound. The tree lists
#            (4, 4, 1, euler) in no table: the colour is a request key; the sound needs a REFINE_SOUND_ON row on
#            ltx-rt (here the process answers yes for this cell's clips only). Not servable from request keys alone.
#   e51      5 small + 1 full, Euler, the same way (row (5, 5, 1, euler)).
#   e31cs    3 + 1 with the colour step and the refine pass's sound asked for by key: the tree's tables already turn
#            both on for (3, 3, 1, euler) on this clip, so its settings equal fast31a's.
# Jobs j2 (fast31x10, e41x10, e51x10) and j3 (fast31x10, e31csx10): 10 requests of each at once (b10_2062.py).
# The older arms' helpers below (Sol stages, small first pass) stay unused. to_qkv stays hifi2 as served (part h).
# A cell is one request serving sends: length, recipe (RECIPES: small forwards + learned upscale + full forwards),
# pictures (req: fl first + last, st start only, tx none) and the request env serving sends for it (request_env).
#   pair cell:   MINIMAX_H3_LCM_DEVICE_STEP=1 (side `on`) against the switch unset (side `off`), both in this process
#                on the same pictures and noise per seed. Two blocks, off then on, fasth3_ab.plan()'s order.
#   single cell: one block (job j1's two Euler 4-forward blocks).
# A block's first clip is untimed; a process's first block has T2062_WARM0 (2) untimed clips, as fasth3_ab.plan()
# gives: fasth3_ab's table leaves out a process's first two clips. Each untimed clip starts with the pipeline's kept
# prompt and picture encodes forgotten (_forget): without that the `on` block of a pair, which repeats the `off`
# block's pictures, would skip the picture encode (0.25 s a clip in task 2062's rows) and `off` would not. So in every
# block the last untimed clip is the first sight of its prompt and the timed clips follow it the same way on both
# sides: with pictures in the prompt (PK=1, fl and st) every clip encodes; a text-only prompt (PK=0, tx) is encoded
# and read back in the first timed clip and uploaded from the second on (sections_s["encoder"] shows which).
# Rows: rows.jsonl (row: load | clip | cell | cut | done | failed), every row as it happens. clips.jsonl: the clip
# rows of the cells that ended, for `fasth3_ab.py table clips.jsonl` (field `arm` is the block, `kind` warm | timed).
# Exports (round 1's timed clips of a cell with export on, T2062_EXPORT=1): clip-, ykeys-, audio-<block>-s<seed>.
# No device: `python drive2062.py plan [job ...]` prints each job's blocks, clips, AdaLN rows and rough seconds.
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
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

ROOT = Path(os.environ.get("T2062_ROOT") or ".")
IN = Path(os.environ.get("T2062_IN") or ".")
JOB = os.environ.get("T2062_JOB", "")
LABEL = os.environ.get("T2062_LABEL", JOB)
TAG = os.environ.get("TT_DEVICE_MCP_JOB_TAG", "nojob").split("-")[0]
DEADLINE = float(os.environ.get("T2062_DEADLINE") or 0)
FIRST_S = float(os.environ.get("T2062_FIRST_S") or 60)
EXPORT = os.environ.get("T2062_EXPORT", "1") == "1"
WARM0 = int(os.environ.get("T2062_WARM0") or 2)
PART = os.environ.get("T2062_PART", "h")
SEEDS = (42, 43, 44)
H, W = 768, 1344
K = "MINIMAX_H3_"
DEVICE_STEP = K + "LCM_DEVICE_STEP"  # pme._LCM_DEVICE_STEP_ENV, checked at load
DENSE = {"H3_SOL_DENSE_JOB": "1"}  # serving: a text job of 8 forwards longer than 6 s (h3.py:578-587, 950-951)
# sampler, forwards [small, full] (one AdaLN schedule a stage), the pipeline's num_inference_steps as serving passes
# it, and a steady 10 s clip's rough seconds
RECIPES = {
    "e31": {"sampler": "euler", "stages": [3, 1], "steps": 4, "clip_s": 6.5},
    # task 2062: 4 and 5 small forwards with 1 full (steps = small + 1, as e31); clip_s from task 2055's forwards
    "e41": {"sampler": "euler", "stages": [4, 1], "steps": 5, "clip_s": 7.4},
    "e51": {"sampler": "euler", "stages": [5, 1], "steps": 6, "clip_s": 8.1},
    # task 2055: the fast recipe with 2 full forwards and nothing else changed
    "e32": {"sampler": "euler", "stages": [3, 2], "steps": 4, "clip_s": 8.5},
    "l83": {"sampler": "lcm", "stages": [8, 3], "steps": 9, "clip_s": 14.0},
    "l43": {"sampler": "lcm", "stages": [4, 3], "steps": 5, "clip_s": 11.5},
    # update 09:04 PST 12-16 (web default forwards): fewer forwards beside 8 + 3, steps = small + 1 as for l83 and l43
    "l62": {"sampler": "lcm", "stages": [6, 2], "steps": 7, "clip_s": 11.0},
    "l42": {"sampler": "lcm", "stages": [4, 2], "steps": 5, "clip_s": 9.5},
    # task 1994: 8 small + 2 full beside 8 + 3
    "l82": {"sampler": "lcm", "stages": [8, 2], "steps": 9, "clip_s": 12.0},
    # job j3 (coordinator update 20:55 PST 12-16): the count of small forwards beside 8 + 3, steps = small + 1
    "l73": {"sampler": "lcm", "stages": [7, 3], "steps": 8, "clip_s": 13.3},
    "l63": {"sampler": "lcm", "stages": [6, 3], "steps": 7, "clip_s": 12.7},
    # a stream's text clip today: one pass of 4 at full size, the worker's sampler (Euler); serving sends
    # LOWRES_STEPS=0 (LOWRES_OFF_CELLS, h3.py:367, 945) and steps = forwards + 1 (job_steps, h3.py:575)
    "p4": {"sampler": None, "stages": [0, 4], "steps": 5, "clip_s": 10.5},
}
PROC_S = 85  # a job's second process: pytest start, device open and the load
LOAD_S, COLD_S, EXPORT_S = 60, 35, 2  # rough seconds: the load, a shape's first clip in a process, one export
KEEP = (
    "packed sequence",
    "low-res first stage",
    "learned latent upscale",
    "refine pass",
    "denoise breakdown",
    "sampler:",
    "attention:",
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


ABA = (
    "off",
    "on",
    "off2",
)  # both orders in one job (steer 08:42 PST 12-16): on beside the off block before and after it


def _cell(
    name,
    seconds,
    recipe,
    req,
    pk,
    pair=True,
    rounds=1,
    export=True,
    extra=None,
    sides=("off", "on"),
    seeds=None,
    on=False,
    part="h",
):
    """on: a pair=False cell runs with MINIMAX_H3_LCM_DEVICE_STEP=1 (task 1994).
    part: the process of the job that runs it: h (to_qkv hifi2, as served) or l (to_qkv lofi).
    pk: MINIMAX_H3_PROMPT_KEYFRAMES as serving's request_env sends it for mode h3-10eros-max (h3.py:949)."""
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
        "on": on,
        "part": part,
    }


DENSE = {"H3_SOL_ATTN": "0"}  # serving's worker env (tt-project/t1971/SERVED-RECIPES.md:7)
SIZE, SOL_STAGES = K + "LOWRES_SIZE", "T2062_SOL"
SMALL03 = {**DENSE, SIZE: "736x416"}
SSMALL = {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2", SOL_STAGES: "small"}
SCARD = {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2", SOL_STAGES: "small,full"}
PARTS = {"h": "hifi2", "l": "lofi"}  # MINIMAX_H3_QKV_MM_FIDELITY of each part's process


def _web(name, extra, recipe="l83", **kw):
    return _cell(name, 10, recipe, "fl", "1", pair=False, on=True, extra=extra, **kw)


SOUND_ROW, COLOR = "T2062_SOUND_ROW", K + "REFINE_COLOR"


def _fast(name, recipe, extra=DENSE):
    """Task 2062: request keys only (serving's worker env and the recipe's keys); MINIMAX_H3_LCM_DEVICE_STEP stays
    unset, so the tree's own tables pick the sampler step, the pass that gives the sound and the colour step."""
    return _cell(name, 10, recipe, "fl", "1", pair=False, on=False, extra=extra)


# e41, e51, e31cs: the recipe as 3 + 1 is served (the refine pass's sound and the colour const). The tree lists neither
# for (4, 4, 1, euler) and (5, 5, 1, euler): the colour is a request key, the sound needs a REFINE_SOUND_ON row on
# ltx-rt (this process only). For (3, 3, 1, euler) the tree's tables already give both.
ROW = {**DENSE, COLOR: "const", SOUND_ROW: "1"}
# a cell name never ends in 2 (order(): such an arm is not exported)
JOBS = {  # one job: 8 + 3 as served, fast 3 + 1 as served, then the three recipes, same noise per seed, one process
    "j1": [_fast("srv", "l83"), _fast("fast31a", "e31"), _fast("e41", "e41", ROW), _fast("e51", "e51", ROW), _fast("e31cs", "e31", ROW)],
}


def _b10(name, recipe, extra=DENSE):
    """10 requests of one recipe at once (b10_2062.py runs these cells; its host thread exports and times the file)."""
    cell = _cell(name, 10, recipe, "fl", "1", pair=False, on=False, export=False, extra=extra)
    cell.update(seeds=tuple(range(42, 52)), batch=10)
    return cell


# j2 and j3: fast 3 + 1 as served (the same-job reference of the seconds), then the recipes, 10 at once each, back to
# back in one process; a cut job is sent again for the cells left. j3's two blocks have the same settings (the tree's
# tables give 3 + 1 the colour step and the refine pass's sound): their difference is the run-to-run difference.
JOBS["j2"] = [_b10("fast31x10", "e31"), _b10("e41x10", "e41", ROW), _b10("e51x10", "e51", ROW)]
JOBS["j3"] = [_b10("fast31x10", "e31"), _b10("e31csx10", "e31", ROW)]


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
        **cell["extra"],  # after the defaults: an arm may send its own LOWRES_SCALE
    }


SOL_KEYS = (
    "H3_SOL_ATTN",
    "H3_SOL_DENSE_STEPS",
    "H3_SOL_TAU",
    "H3_SOL_DENSE_LAYERS",
    "H3_SOL_POOLED",
    "H3_SOL_COUNT_LOWRES",
)
REQUEST_KEYS = (
    tuple(request_env(JOBS["j1"][0])) + (DEVICE_STEP, SIZE, SOL_STAGES, SOUND_ROW, COLOR) + SOL_KEYS
)  # every key a request sets: unset before each clip


def shape_of(cell):
    return (cell["frames"], cell["req"], cell["recipe"], tuple(sorted(cell["extra"].items())))


def _enter(shapes, cell):
    """A change of what the cell sends (the attention schedule releases the denoise traces) makes every shape cold."""
    if any(s[3] != shape_of(cell)[3] for s in shapes):
        shapes.clear()
    shapes.add(shape_of(cell))


def _opens(cells, i):
    """Cell i is the first of its process."""
    return i == 0 or cells[i - 1]["part"] != cells[i]["part"]


def _same_part(cells, i):
    return [c for c in cells[:i] if c["part"] == cells[i]["part"]]


def _before(cells):
    shapes = set()
    for c in cells:
        _enter(shapes, c)
    return shapes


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
                "side": clip["arm"].rsplit("-", 1)[1] if cell["pair"] else ("on" if cell["on"] else "one"),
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
    cold = 0 if shape_of(cell) in shapes else COLD_S
    return len(clips) * clip_s(cell) + cold + EXPORT_S * sum(c["export"] for c in clips)


def cell_need(cell, shapes):
    """Seconds a cell that does not open its process must have left to start."""
    return 1.15 * cell_s(cell, False, shapes) + 15


def tries(cells, budget):
    """[(cells, rough seconds)] a try: what the cut before a cell (cell_need) leaves each job of `budget` s."""
    out, todo = [], list(cells)
    while todo:
        t, shapes, ran, part = LOAD_S, set(), [], todo[0]["part"]
        while todo:
            new = todo[0]["part"] != part  # the job's next process: its start and load, and nothing compiled yet
            if new:
                shapes = set()
            if (
                ran
                and t + (PROC_S + cell_s(todo[0], True, shapes) if new else cell_need(todo[0], shapes)) > budget - 30
            ):
                break
            t += PROC_S * new + cell_s(todo[0], new or not ran, shapes)
            _enter(shapes, todo[0])
            part = todo[0]["part"]
            ran.append(todo.pop(0)["name"])
        out.append((ran, round(t)))
    return out


def plan_text(job, budget=570):
    cells = JOBS[job]
    lines, counts = [], {"warm": 0, "timed": 0, "export": 0}
    for i, cell in enumerate(cells):
        clips, stages = order(cell, _opens(cells, i)), RECIPES[cell["recipe"]]["stages"]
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
                cell_s(cell, _opens(cells, i), _before(_same_part(cells, i))),
            )
        )
        for name, n in blocks.items():
            lines.append(
                "    block %-11s %d untimed + %d timed, %d exported" % (name, n["warm"], n["timed"], n["export"])
            )
    rows = {r: 9 * sum(RECIPES[r]["stages"]) for r in dict.fromkeys(c["recipe"] for c in cells)}
    most = sum(rows[r] for r, _ in {(c["recipe"], c["frames"]) for c in cells})
    got = tries(cells, budget)
    total = LOAD_S + sum(
        PROC_S * (i > 0 and _opens(cells, i)) + cell_s(c, _opens(cells, i), _before(_same_part(cells, i)))
        for i, c in enumerate(cells)
    )
    head = (
        "%s: %d cells, %d clips (%d untimed, %d timed, %d exported), about %d s in its processes; %d job(s) of %d s"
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
    logger.info("T2062 ROW " + json.dumps(row)[:1200])
    return row


QSH = os.environ.get("QUIET_SH")  # the broker-box kit's quiet.sh (a job sent with BROKER_BOX_QUIET=1); unset: no-op
GATE = {}


def _quiet(*args, wait=0):
    """quiet.sh gate | mark start | mark end, outside every timed window."""
    if not QSH:
        return None
    try:
        p = subprocess.Popen(["bash", QSH, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if wait:
            p.wait(timeout=wait)
        return p
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.info(f"t2062: quiet {args}: {exc}")
        return None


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


SOL_SEEN = []  # [stage, dense] of each forward of the clip in hand, as the pipeline's own rule gave it: its row


def _sol_on_stages(pipeline):
    """Let a request that sends H3_SOL_ATTN=1 and T2062_SOL=<small|small,full> run those stages under the Sol
    schedule. The tip's _denoise_lowres and _denoise_refine call _denoise(first_stage=True), and _set_sol_attention
    and _is_sol_dense_step keep a first stage dense, so no key reaches those forwards. Here the two see
    first_stage=False while a named stage of such a request runs, and nothing else changes: _denoise itself still
    gets first_stage=True (the sampler choice, the prompt left in place, no step cache default). A full stage that is
    named counts its forwards after the 8 small ones, as the card's node goes by sigma over the whole schedule
    (H3_SOL_DENSE_STEPS=2: small 1-2 dense, everything after sparse). Every other request is untouched.
    A patch of this process for task 2062's rows; a landing needs the switch in the tree."""
    where = []
    lowres, refine = pipeline._denoise_lowres, pipeline._denoise_refine
    set_sol, is_dense = pipeline._set_sol_attention, pipeline._is_sol_dense_step

    def sol():
        named = os.environ.get(SOL_STAGES, "").split(",")
        return bool(where) and os.environ.get("H3_SOL_ATTN") == "1" and where[-1] in named

    def stage(name, call):
        def run(*args, **kw):
            where.append(name)
            try:
                return call(*args, **kw)
            finally:
                where.pop()

        return run

    def set_sol_(transformer, rung, logical_n, sink_tokens, *, first_stage=False):
        return set_sol(transformer, rung, logical_n, sink_tokens, first_stage=first_stage and not sol())

    def is_dense_(step, first_stage=False, **kw):
        on = sol()
        dense = is_dense(step + (8 if on and where[-1] == "full" else 0), first_stage and not on, **kw)
        if where:
            SOL_SEEN.append([where[-1], bool(dense) or pipeline._sol_schedule is None])  # no schedule: dense ring
        return dense

    pipeline._denoise_lowres, pipeline._denoise_refine = stage("small", lowres), stage("full", refine)
    pipeline._set_sol_attention, pipeline._is_sol_dense_step = set_sol_, is_dense_


SOUND_SEEN = []  # [recipe, listed] of each refine_sound_listed call of the clip in hand: its row's sound_listed


def _recipe_row(cell):
    """The tree's recipe tuple of a two-pass cell: (small forwards, the request's forwards, full forwards, sampler)."""
    r = RECIPES[cell["recipe"]]
    return [r["stages"][0], r["steps"] - 1, r["stages"][1], r["sampler"]]


def _refine_sound_rows(pipeline, cells):
    """Task 2062: no row is added to policy.REFINE_SOUND_ON: this records what the pipeline's own call answered for
    each clip (its row's sound_listed). Only a cell that sends T2062_SOUND_ROW=1 (e41, e51, e31cs) is answered yes for
    its own clips, as a row on ltx-rt would; `added` names the rows a landing would need for them."""
    from models.tt_dit.pipelines.minimax_h3 import policy

    weights = pipeline._tile_overlap_weights()
    rows = list(policy.REFINE_SOUND_ON.get(weights, ()))
    assert (8, 8, 3, "lcm") in rows and (3, 3, 1, "euler") in rows, (weights, rows)
    assert (4, 4, 1, "euler") not in rows and (5, 5, 1, "euler") not in rows, (weights, rows)
    want = {tuple(_recipe_row(c)) for c in cells if c["extra"].get(SOUND_ROW) == "1"}
    added = sorted(list(r) for r in want if r not in rows)
    inner = pme.refine_sound_listed

    def listed(env, w, recipe):
        got = inner(env, w, recipe) or os.environ.get(SOUND_ROW) == "1"
        SOUND_SEEN.append([list(recipe), bool(got)])
        return got

    pme.refine_sound_listed = listed
    return added


def _forwards(cell):
    """Which of the recipe's forwards run dense and which sparse, and the first pass's size (the label of the
    cell's rows)."""
    small, full = RECIPES[cell["recipe"]]["stages"]
    named = cell["extra"].get(SOL_STAGES, "").split(",")
    sol = "Sol tau 1.13 every block"
    return "%d small %s at %s + %d full %s" % (
        small,
        "(1-2 dense, 3-%d %s)" % (small, sol) if "small" in named else "dense",
        cell["extra"].get(SIZE, "896x512"),
        full,
        sol if "full" in named else "dense",
    )


def _forget(pipeline):
    """Before each untimed clip: as a process that has seen no request, no kept prompt encode, no kept picture rows.
    After a block's last untimed clip the pipeline reuses as serving's does (a repeated text-only prompt uploads
    from its third run), the same on both sides of a pair whichever block opens the process."""
    pipeline._prompt_reuse.clear()
    pipeline._keyframe_reuse.clear()


def _side(name):
    """off (and a single block): the switch unset, the host LCM step. on: MINIMAX_H3_LCM_DEVICE_STEP=1."""
    os.environ.pop(DEVICE_STEP, None)
    if name == "on":
        os.environ[DEVICE_STEP] = "1"


# ---- clips -------------------------------------------------------------------------------------------------------
def _clip(pipeline, prompt, pictures, cell, clip):
    recipe = RECIPES[cell["recipe"]]
    env = request_env(cell)
    for key in REQUEST_KEYS:
        os.environ.pop(key, None)
    os.environ.update(env)
    _side(clip["side"])
    SOL_SEEN.clear()
    SOUND_SEEN.clear()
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
        "num_inference_steps": recipe["steps"],
        "wall_s": round(wall, 3),
        "sections_s": sections,
        "step_end_s": step_end,
        "stage_steps": recipe["stages"],
        "sol_steps": [list(x) for x in SOL_SEEN],
        "sound_listed": [list(x) for x in SOUND_SEEN],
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


def _qkv_built(pipeline):
    """The to_qkv matmul fidelity the built model holds (its first block's attentions), for the load row."""
    try:
        block = pipeline._transformer.transformer_blocks[0]
        return sorted(
            {
                str(v.qkv_compute_kernel_config.math_fidelity)
                for v in vars(block).values()
                if hasattr(v, "qkv_compute_kernel_config")
            }
        )
    except Exception as e:  # a record only: never fails the job
        return f"unread: {e!r}"[:120]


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
        if _stop(max(FIRST_S if n == 0 else 25, 1.25 * rough + 10), n, clip["arm"]):
            return None
        timed = clip["kind"] == "timed"
        if not timed:
            _forget(pipeline)
            if "p" not in GATE:
                GATE["p"] = _quiet("gate")  # waits for a quiet host while the process's untimed clips run
        elif GATE.get("p") is not None:
            try:
                GATE["p"].wait(timeout=160)
            except subprocess.TimeoutExpired:
                logger.info("t2062: quiet gate still waits after 160 s")
            GATE["p"] = None
        if timed:
            _quiet("mark", "start", wait=20)
        frames, audio, result, row = _clip(pipeline, prompt, _pictures(picture, clip["shift"]), cell, clip)
        if timed:
            _quiet("mark", "end", wait=20)
        _enter(shapes, cell)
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
    todo = [c for c in cells if c["part"] == PART and not (ROOT / f"done-{c['name']}").exists()]
    assert os.environ.get(K + "QKV_MM_FIDELITY") == PARTS[PART], (PART, os.environ.get(K + "QKV_MM_FIDELITY"))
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
        _sol_on_stages(pipeline)
        sound_rows = _refine_sound_rows(pipeline, cells)
        ladder = _serve_ladder(pipeline)
        # the switch's name: the pipeline module up to head 02551066d492, policy.py from the tip that lists the jobs
        dev_env = getattr(pme, "_LCM_DEVICE_STEP_ENV", None)
        if dev_env is None:
            from models.tt_dit.pipelines.minimax_h3 import policy as _policy

            dev_env = _policy.LCM_DEVICE_STEP_ENV
        assert dev_env == DEVICE_STEP, dev_env
        assert isinstance(pipeline._prompt_reuse, dict) and isinstance(pipeline._keyframe_reuse, dict)
        prompt = (IN / "prompt.txt").read_text().strip() + TAIL
        picture = Image.open(IN / "home.png").convert("RGB")
        assert picture.size == (W, H), picture.size
        _append(
            {
                "row": "load",
                "part": PART,
                "qkv_env": os.environ.get(K + "QKV_MM_FIDELITY"),
                "qkv_built": _qkv_built(pipeline),
                "cells": [c["name"] for c in todo],
                "refine_sound_rows_added": sound_rows,
                "skipped": [c["name"] for c in cells if c not in todo],
                "ladder_near": [r for r in ladder if 75000 <= r <= 84000],
                "ladder_len": len(ladder),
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
        took = round(time.perf_counter() - t, 2)
        _append({"row": "cell", "cell": cell["name"], "forwards": _forwards(cell), "clips": len(rows), "cell_s": took})
    if all((ROOT / f"done-{c['name']}").exists() for c in cells):
        (ROOT / "done").touch()
    _append({"row": "done", "part": PART, "total_s": round(time.perf_counter() - t0, 2), **_host()})


if PLAN:
    if sys.argv[1:2] == ["parts"] and sys.argv[2:3] and sys.argv[2] in JOBS:  # the parts with cells left, for run2062.sh
        left = [c for c in JOBS[sys.argv[2]] if not (ROOT / f"done-{c['name']}").exists()]
        print(" ".join(dict.fromkeys(c["part"] for c in left)))
        sys.exit(0)
    if sys.argv[1:2] != ["plan"] or any(j not in JOBS for j in sys.argv[2:]):
        sys.exit("usage: python drive2062.py plan [%s ...]" % " | ".join(JOBS))
    print("\n".join(plan_text(j) for j in sys.argv[2:] or JOBS))
else:
    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]

    @pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
    def test_t2062(mesh_device):
        signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
        try:
            _run(mesh_device)
        except Exception:
            _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
            logger.error("T2062 FAILED\n" + traceback.format_exc()[-3000:])
            (ROOT / "failed").touch()
            raise
