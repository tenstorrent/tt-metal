# Task 2054 box driver: ErosMax fast (v1t), 1344x768, serving's 2048-row ladder, the web default (8 small + 3 full
# LCM forwards, learned upscaler, device LCM step on, dense ring), 10 s. One process with one model load runs the
# groups of the job T2054_JOB names (JOBS below), in order; a group whose done-<group> file is in the output root is
# skipped, so a job that was cut is sent again under the same job name (a group cut mid-way runs again whole).
# The arms differ in two decode keys only, set in os.environ before each pipeline call (ARMS) and both unset before
# every clip (REQUEST_KEYS). The pipeline reads both in every job (_set_decode_tile_overlap, _decoder_fidelity):
#   srv   as served: H3_VAE_TILE_OVERLAP=32, H3_VAE_DECODER_MM_FIDELITY unset (attn: HiFi4 on the decoder attention)
#   off   srv + H3_VAE_DECODER_MM_FIDELITY=off
#   ov64  srv with H3_VAE_TILE_OVERLAP unset (the VAE's own 64 px)
# Group d (first + last pictures from home.png, PK=1: task 2040's clip): 4 untimed clips srv, srv, ov64, off (kind
#   warm, pictures of their own: each decode setting's programs exist before a timed clip), then round 1 per seed
#   srv, off, ov64 (timed, exported; srv is task 2040's j3 srv: same seed, pictures and noise), then round 2 per seed
#   srv, off (timed, seconds only).
# Group x (the fine-text cell: the start picture ex4-first.png alone, its prompt, PK=0 as serving sends a start
#   picture job): per seed xsrv, xoff, then xrep (the srv setting again) on the last seed. Kind untimed: seconds
#   recorded, no quiet mark; all exported.
# Each untimed clip starts with the pipeline's kept prompt and picture encodes forgotten (_forget).
# Rows: rows.jsonl (row: start | load | clip | cell | cut | done | failed), every row as it happens; the start row
# (kind start) holds the chip clock and the host state before the load. clips.jsonl: the clip rows of the groups that
# ended, for `fasth3_ab.py table clips.jsonl`: `cell` and `arm` are the arm, `group` d | x, `kind` warm | timed |
# untimed, `vae_env` the two keys as the clip ran (null: unset), `vae_seen` what the VAE held after the clip.
# Exports (T2054_EXPORT=1): clip-, ykeys-, audio-<arm>-s<seed>.
# No device: `python drive2054.py plan [job ...]` prints each job's clips and rough seconds.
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

ROOT = Path(os.environ.get("T2054_ROOT") or ".")
IN = Path(os.environ.get("T2054_IN") or ".")
JOB = os.environ.get("T2054_JOB", "")
LABEL = os.environ.get("T2054_LABEL", JOB)
TAG = os.environ.get("TT_DEVICE_MCP_JOB_TAG", "nojob").split("-")[0]
DEADLINE = float(os.environ.get("T2054_DEADLINE") or 0)
FIRST_S = float(os.environ.get("T2054_FIRST_S") or 60)
EXPORT = os.environ.get("T2054_EXPORT", "1") == "1"
WARM0 = int(os.environ.get("T2054_WARM0") or 2)
PART = os.environ.get("T2054_PART", "h")
SEEDS = (42, 43, 44)
H, W = 768, 1344
K = "MINIMAX_H3_"
DEVICE_STEP = K + "LCM_DEVICE_STEP"  # pme._LCM_DEVICE_STEP_ENV, checked at load
DENSE = {"H3_SOL_DENSE_JOB": "1"}  # serving: a text job of 8 forwards longer than 6 s (h3.py:578-587, 950-951)
# sampler, forwards [small, full] (one AdaLN schedule a stage), the pipeline's num_inference_steps as serving passes
# it, and a steady 10 s clip's rough seconds
RECIPES = {
    "e31": {"sampler": "euler", "stages": [3, 1], "steps": 4, "clip_s": 6.5},
    "l83": {"sampler": "lcm", "stages": [8, 3], "steps": 9, "clip_s": 13.5},  # 2040 j3: 13.36-13.47 s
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
LOAD_S, COLD_S, EXPORT_S = 54, 35, 2  # rough seconds: the load, a shape's first clip in a process, one export
# the plan's extra seconds of a group's first clip: d opens the process (task 2040's job j3: 30.4-37.7 s against
# 13.4 s steady), x is a new request form behind it
FIRST_EXTRA_S = {"d": 20, "x": COLD_S}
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
SIZE, SOL_STAGES = K + "LOWRES_SIZE", "T2054_SOL"
SMALL03 = {**DENSE, SIZE: "736x416"}
SSMALL = {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2", SOL_STAGES: "small"}
SCARD = {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2", SOL_STAGES: "small,full"}
PARTS = {"h": "hifi2", "l": "lofi"}  # MINIMAX_H3_QKV_MM_FIDELITY of each part's process


def _web(name, extra, recipe="l83", **kw):
    return _cell(name, 10, recipe, "fl", "1", pair=False, on=True, extra=extra, **kw)


# the two decode keys (policy.VAE_TILE_OVERLAP_ENV, policy.VAE_DECODER_FIDELITY_ENV: checked at load) and each arm's
OVERLAP, FIDELITY = "H3_VAE_TILE_OVERLAP", "H3_VAE_DECODER_MM_FIDELITY"
VAE_KEYS = (OVERLAP, FIDELITY)
SRV, OFF = {OVERLAP: "32"}, {OVERLAP: "32", FIDELITY: "off"}
ARMS = {"srv": SRV, "off": OFF, "ov64": {}, "xsrv": SRV, "xoff": OFF, "xrep": SRV}
WARM = ("srv", "srv", "ov64", "off")  # group d's untimed clips
JOBS = {  # one job: group d (timed), then the fine-text group x; serving's request for each (PK: h3.py:949)
    "j1": [_web("d", DENSE), _cell("x", 10, "l83", "st", "0", pair=False, on=True, extra=DENSE)],
}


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
    tuple(request_env(JOBS["j1"][0])) + (DEVICE_STEP, SIZE, SOL_STAGES) + SOL_KEYS + VAE_KEYS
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


def order(cell, first=True):
    """The group's clips in run order (`first` changes nothing: d's untimed clips run in every process that runs d).
    A timed clip's pictures are its round's and seed's, the same for every arm; an untimed clip of d has pictures of
    its own; x sends its start picture as it is (shift 0)."""
    side = "on" if cell["on"] else "one"

    def clip(arm, seed, kind, rnd, shift, export):
        return {
            "arm": arm,
            "seed": seed,
            "kind": kind,
            "side": side,
            "round": rnd,
            "shift": shift,
            "export": bool(export and cell["export"] and EXPORT),
        }

    seeds = cell["seeds"]
    if cell["name"] == "x":
        out = [clip(arm, seed, "untimed", 1, 0, True) for seed in seeds for arm in ("xsrv", "xoff")]
        return out + [clip("xrep", seeds[-1], "untimed", 1, 0, True)]
    out = [clip(arm, seeds[0], "warm", 0, 100 + i, False) for i, arm in enumerate(WARM)]
    for rnd, arms in ((1, ("srv", "off", "ov64")), (2, ("srv", "off"))):
        out += [clip(arm, seed, "timed", rnd, 10 * rnd + seed - 41, rnd == 1) for seed in seeds for arm in arms]
    return out


def clip_s(cell):
    return RECIPES[cell["recipe"]]["clip_s"] * cell["frames"] / 243


def cell_s(cell, first, shapes):
    """Rough seconds of a cell in a process that has run `shapes`."""
    clips = order(cell, first)
    cold = 0 if shape_of(cell) in shapes else FIRST_EXTRA_S[cell["name"]]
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
    lines, counts, t = [], {"warm": 0, "timed": 0, "untimed": 0, "export": 0}, LOAD_S
    for i, cell in enumerate(cells):
        clips, stages = order(cell, _opens(cells, i)), RECIPES[cell["recipe"]]["stages"]
        env = request_env(cell)
        sent = "PK=%s%s" % (cell["pk"], "".join(" %s=%s" % kv for kv in cell["extra"].items()))
        lines.append(
            "  group %s: %s %s %2d s %3d frames %s %s, %d forwards (%d rows + %d rows), about %.0f s"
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
        for n, c in enumerate(clips):
            counts[c["kind"]] += 1
            counts["export"] += c["export"]
            rough = clip_s(cell) + (FIRST_EXTRA_S[cell["name"]] if n == 0 else 0) + EXPORT_S * c["export"]
            t += rough
            lines.append(
                "    %2d %-4s s%d %-7s round %d shift %3d %-9s %s=%-4s %s=%-4s %4.1f s, ends about %3.0f s"
                % (
                    n,
                    c["arm"],
                    c["seed"],
                    c["kind"],
                    c["round"],
                    c["shift"],
                    "exported" if c["export"] else "-",
                    "overlap",
                    ARMS[c["arm"]].get(OVERLAP, "-"),
                    "precision",
                    ARMS[c["arm"]].get(FIDELITY, "-"),
                    rough,
                    t,
                )
            )
    rows = {r: 9 * sum(RECIPES[r]["stages"]) for r in dict.fromkeys(c["recipe"] for c in cells)}
    most = sum(rows[r] for r, _ in {(c["recipe"], c["frames"]) for c in cells})
    got = tries(cells, budget)
    total = LOAD_S + sum(
        PROC_S * (i > 0 and _opens(cells, i)) + cell_s(c, _opens(cells, i), _before(_same_part(cells, i)))
        for i, c in enumerate(cells)
    )
    head = (
        "%s: %d groups, %d clips (%d warm, %d timed, %d untimed, %d exported), about %d s with the load;"
        " %d job(s) of %d s (the driver's deadline: %d s)"
        % (
            job,
            len(cells),
            counts["warm"] + counts["timed"] + counts["untimed"],
            counts["warm"],
            counts["timed"],
            counts["untimed"],
            counts["export"],
            total,
            len(got),
            budget,
            budget - 30,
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
    if len(cells) > 1:
        split += "; %s starts in the first job only with %d s left behind %s (the plan leaves %d s)" % (
            cells[1]["name"],
            cell_need(cells[1], _before(cells[:1])),
            cells[0]["name"],
            budget - 30 - LOAD_S - cell_s(cells[0], True, set()),
        )
    return "\n".join([head] + lines + [tail, split])


# ---- rows --------------------------------------------------------------------------------------------------------
def _append(row):
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "label": LABEL, "job": TAG, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T2054 ROW " + json.dumps(row)[:1200])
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
        logger.info(f"t2054: quiet {args}: {exc}")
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
    """Let a request that sends H3_SOL_ATTN=1 and T2054_SOL=<small|small,full> run those stages under the Sol
    schedule. The tip's _denoise_lowres and _denoise_refine call _denoise(first_stage=True), and _set_sol_attention
    and _is_sol_dense_step keep a first stage dense, so no key reaches those forwards. Here the two see
    first_stage=False while a named stage of such a request runs, and nothing else changes: _denoise itself still
    gets first_stage=True (the sampler choice, the prompt left in place, no step cache default). A full stage that is
    named counts its forwards after the 8 small ones, as the card's node goes by sigma over the whole schedule
    (H3_SOL_DENSE_STEPS=2: small 1-2 dense, everything after sparse). Every other request is untouched.
    A patch of this process for task 2040's rows; a landing needs the switch in the tree."""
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


def _refine_sound_rows(pipeline, cells):
    """Job j3: every arm returns its refine pass's sound, as 8 + 3 does. policy.REFINE_SOUND_ON lists (8, 8, 3, lcm)
    of these recipes only, so another count of forwards would return its first pass's sound with request keys alone.
    This adds each cell's row for the loaded transformer file in this process (a pass needs the row on ltx-rt) and
    records what the pipeline's own call answered for each clip."""
    from models.tt_dit.pipelines.minimax_h3 import policy

    weights = pipeline._tile_overlap_weights()
    rows = list(policy.REFINE_SOUND_ON.get(weights, ()))
    assert (8, 8, 3, "lcm") in rows, (weights, rows)
    added = []
    for c in cells:
        r = RECIPES[c["recipe"]]
        row = (r["stages"][0], r["steps"] - 1, r["stages"][1], r["sampler"])
        if row not in rows:
            rows.append(row)
            added.append(list(row))
    policy.REFINE_SOUND_ON = {**policy.REFINE_SOUND_ON, weights: tuple(rows)}
    inner = pme.refine_sound_listed

    def listed(env, w, recipe):
        got = inner(env, w, recipe)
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
    os.environ.update(ARMS[clip["arm"]])  # both keys were unset above (REQUEST_KEYS): the arm's setting alone
    vae_env = {k: os.environ.get(k) for k in VAE_KEYS}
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
        "cell": clip["arm"],
        "arm": clip["arm"],
        "group": cell["name"],
        "vae_env": vae_env,
        "vae_seen": _vae_seen(pipeline),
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


def _vae_seen(pipeline):
    """What the clip's decode ran with, read back from the VAE after it: the tile overlap in px (and the strip
    packing that goes with a set overlap) and, over the decoder's blocks, the math fidelity of the attention's SDPA
    and to_qkv and of ff1 (attn: HiFi4, HiFi4 and the op's own; off: each op's own)."""
    try:
        vae = pipeline._vae
        blocks = list(vae.decoder.transformer_blocks)

        def fid(config):
            return str(getattr(config, "math_fidelity", None))

        return {
            "tile_overlap": int(vae.decode_tile_overlap),
            "pack_spare_columns": bool(vae.pack_spare_columns),
            "sdpa": sorted({fid(b.attn.sdpa_compute_kernel_config) for b in blocks}),
            "to_qkv": sorted({fid(b.attn.to_qkv.compute_config) for b in blocks}),
            "ff1": sorted({fid(b.ff1.compute_config) for b in blocks}),
        }
    except Exception as e:  # a record only: never fails the job
        return f"unread: {e!r}"[:120]


def _worker_vae():
    """The two decode keys as the worker env holds them between groups: serving's (srv)."""
    for key in VAE_KEYS:
        os.environ.pop(key, None)
    os.environ.update(SRV)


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
            if clip["kind"] == "warm" and "p" not in GATE:  # x has no timed clip: no gate for it
                GATE["p"] = _quiet("gate")  # waits for a quiet host while the process's untimed clips run
        elif GATE.get("p") is not None:
            try:
                GATE["p"].wait(timeout=160)
            except subprocess.TimeoutExpired:
                logger.info("t2054: quiet gate still waits after 160 s")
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
    worker_vae = {k: os.environ.get(k) for k in VAE_KEYS}
    _append({"row": "start", "kind": "start", "host": socket.gethostname(), "vae_env": worker_vae, **_host()})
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
        from models.tt_dit.pipelines.minimax_h3 import policy as _keys

        assert (_keys.VAE_TILE_OVERLAP_ENV, _keys.VAE_DECODER_FIDELITY_ENV) == VAE_KEYS
        assert isinstance(pipeline._prompt_reuse, dict) and isinstance(pipeline._keyframe_reuse, dict)
        prompt = (IN / "prompt.txt").read_text().strip() + TAIL
        picture = Image.open(IN / "home.png").convert("RGB")
        assert picture.size == (W, H), picture.size
        # group x: the fine-text start picture and its prompt, handled as home.png and prompt.txt are
        xprompt = (IN / "ex4-prompt.txt").read_text().strip() + TAIL
        xpicture = Image.open(IN / "ex4-first.png").convert("RGB")
        assert xpicture.size == (W, H), xpicture.size
        given = {"d": (prompt, picture), "x": (xprompt, xpicture)}
        _append(
            {
                "row": "load",
                "part": PART,
                "qkv_env": os.environ.get(K + "QKV_MM_FIDELITY"),
                "qkv_built": _qkv_built(pipeline),
                "vae_env": worker_vae,
                "vae_seen": _vae_seen(pipeline),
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
        rows = _run_cell(pipeline, *given[cell["name"]], cell, i == 0, n, shapes)
        _side("off")
        _worker_vae()
        if rows is None:
            return
        n += len(rows)
        with open(ROOT / "clips.jsonl", "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        (ROOT / f"done-{cell['name']}").touch()
        took = round(time.perf_counter() - t, 2)
        row = {"row": "cell", "cell": cell["name"], "group": cell["name"], "forwards": _forwards(cell)}
        _append({**row, "clips": len(rows), "cell_s": took})
    if all((ROOT / f"done-{c['name']}").exists() for c in cells):
        (ROOT / "done").touch()
    _append({"row": "done", "part": PART, "total_s": round(time.perf_counter() - t0, 2), **_host()})


if PLAN:
    if sys.argv[1:2] == ["parts"] and sys.argv[2:3] and sys.argv[2] in JOBS:  # the parts with groups left to run
        left = [c for c in JOBS[sys.argv[2]] if not (ROOT / f"done-{c['name']}").exists()]
        print(" ".join(dict.fromkeys(c["part"] for c in left)))
        sys.exit(0)
    if sys.argv[1:2] != ["plan"] or any(j not in JOBS for j in sys.argv[2:]):
        sys.exit("usage: python drive2054.py plan [%s ...]" % " | ".join(JOBS))
    print("\n".join(plan_text(j) for j in sys.argv[2:] or JOBS))
else:
    _MESHES = [
        pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8_serving")
    ]

    @pytest.mark.parametrize(("mesh_device", "device_params"), _MESHES, indirect=["mesh_device", "device_params"])
    def test_t2054(mesh_device):
        signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
        try:
            _run(mesh_device)
        except Exception:
            _append({"row": "failed", "error": traceback.format_exc()[-1500:]})
            logger.error("T2054 FAILED\n" + traceback.format_exc()[-3000:])
            (ROOT / "failed").touch()
            raise
