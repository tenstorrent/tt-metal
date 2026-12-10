"""t1700: the checks that need no device and no ttnn. The driver's pure part (drive_flash1700.py, between its
`pure1700` marks) is run by itself: plan tokens with blocks, clip names, the LoFi forwards each arm must show, the
arm refusals, the hook's choice per forward. Then stockeq1700.py and sec1700.py as they are launched, on made-up
records under a scratch folder (default: the git worktree's tmp/selftest1700; it is emptied first).
  python3 -I -B selftest1700.py [<scratch folder whose last part is selftest1700>]     exit 0: every check passed
The made-up records are also written for dry1700.sh's chain test:
  python3 -I -B selftest1700.py --make-blocks <out folder> <label> [<block letters, default A B C D A B C D>]
  python3 -I -B selftest1700.py --make-clips <out folder> <job tag> <label> ...   (the arm is the label's ending)
  python3 -I -B selftest1700.py --make-stock <out folder> <label> <same|diff>     (hashes of task 1693's stock or not)
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = "mos-n243-f6-t"
SEEDS = (44, 42, 43)
# the made-up clip, seconds: text, before the first forward, one dense / LoFi / low-res forward, the upscale after
# the low-res forward, after the last step, audio decode, video decode, and the seconds no mark covers
TEXT, PRE, DENSE, LOFI, LOW, UP, AFTER, AUDIO, DECODE, REST = 0.30, 0.20, 2.05, 1.73, 0.95, 0.15, 0.05, 0.25, 1.20, 0.10
ARMS = ("lr23-lofi-56", "lr23-lofi-last", "lofi-3456", "lofi-456", "lofi-56", "lofi-last", "lr23", "stock", "blocks")  # longest ending first


def pure():
    """The driver's pure part as a dict of names; it needs `re` alone."""
    text = (HERE / "drive_flash1700.py").read_text()
    m = re.search(r"^# ---- pure1700 begin.*?$(.*?)^# ---- pure1700 end", text, re.S | re.M)
    assert m, "drive_flash1700.py has no pure1700 marks"
    assert "ttnn" not in m.group(1) and "import " not in m.group(1), "the pure part imports something"
    ns = {"re": re}
    exec(compile(m.group(1), "drive_flash1700.py:pure1700", "exec"), ns)
    return ns


P = pure()


def record(
    name,
    seed,
    keys,
    *,
    job,
    arm,
    warm=False,
    first=False,
    fresh=False,
    block=None,
    ordinal=None,
    block_lofi=None,
    slow=0.0,
    extra=0.0,
    load=12.0,
    low_event=True,
    ok=True,
    frames=None,
    latent=None,
):
    """One clip record as the driver writes it (the fields sec1700.py, stockeq1700.py and qual1700.sh read)."""
    lofi_env, low_steps, low_scale, force = keys
    want_lofi, want_stages = P["expected"](keys)
    t = TEXT
    marks = {"encoder:start": 0.0, "encoder:end": t, "denoising:start": t}
    t += PRE + extra
    starts, ends, steps, stages = [], [], [], []
    for n in range(6):
        low = want_stages[n] == 1
        secs = LOW if low else (LOFI if n in want_lofi else DENSE + slow)
        starts.append(round(t, 3))
        t += secs
        if low_event or not low:
            ends.append(round(t, 3))
        if low:
            t += UP
        steps.append([n, "LoFi" if n in want_lofi else None, None])
        stage_step = 0 if low else (n - 1 if want_stages[n] == 5 else n)
        forced = bool(force) and not low and (n + 1) in P["lofi_list"](force)
        stages.append([n, 2, None if low else [768, 1344], want_stages[n], stage_step, forced])
    t += AFTER
    marks["denoising:end"] = round(t, 3)
    marks["audio:start"] = round(t, 3)
    t += AUDIO
    marks["audio:end"] = marks["vae:start"] = round(t, 3)
    t += DECODE
    marks["vae:end"] = round(t, 3)
    tag = f"{arm}-{block or ''}-{seed}"
    return {
        "clip": name,
        "seed": seed,
        "job": job,
        "model": "flash",
        "call_s": round(t + REST, 3),
        "marks": marks,
        "step_t": ends,
        "forward_start_t": starts,
        "sdpa_steps": steps,
        "sdpa_stages": stages,
        "sdpa_arm_ok": ok,
        "warm_up_clip": warm,
        "first_clip_of_process": first,
        "first_after_key_change": fresh,
        "block": block,
        "block_ordinal": ordinal,
        "host": {"load1": load, "mem_available_mb": 400000},
        "decode_profile": {"device": 0.80, "blend": 0.25, "readback_join": 0.10, "total": DECODE},
        "decode_tile_overlap": 32,
        "noise_sha256": {"video": f"n{seed}v" * 8, "audio": f"n{seed}a" * 8},
        "latent_sha256": latent or (f"{abs(hash_of(tag)):016x}")[:16],
        "frames_sha256": frames or (f"{abs(hash_of(tag + 'f')):016x}" * 4)[:64],
        "audio_sha256": (f"{abs(hash_of(str(seed) + 'a')):016x}" * 4)[:64],
        "arm": arm,
        "sdpa_lofi_forwards_env": lofi_env,
        "lowres_env": {
            "MINIMAX_H3_LOWRES_STEPS": low_steps,
            "MINIMAX_H3_LOWRES_SCALE": low_scale,
            "MINIMAX_H3_LOWRES_UPSCALE": None,
        },
        "force_lofi": P["lofi_list"](force),
        "force_lofi_env": force if block is None else None,
        "block_lofi_env": block_lofi,
        "build": "a29b7b89691c",
        "overlay_commit": "d9649bb06011aba0e8272a4565e38fc8c6602122",
    }


def hash_of(text):
    """A number from a text that is the same in every process (Python's own hash is not)."""
    h = 1469598103934665603
    for ch in text.encode():
        h = ((h ^ ch) * 1099511628211) % (1 << 63)
    return h


def blocks_plan(letters):
    plan = []
    for i, b in enumerate(letters):
        plan.append(f"b{b}")
        if i == 0:
            plan.append(f"w{CASE}-s{SEEDS[0]}")
        plan += [f"{CASE}-s{s}" for s in SEEDS]
    return plan


def make_blocks(out, label, letters, block_lofi="5,6", slow=None, not_ok=None, low_event=True):
    """A made-up blocks run: results.jsonl of <out>/<label>. `slow`: {block tag: seconds more per dense forward};
    `not_ok`: (block tag, seed) of a clip whose record says its forwards did not run as the block asks."""
    todo = P["plan_clips"](blocks_plan(letters), label, {6})
    d = Path(out) / label
    d.mkdir(parents=True, exist_ok=True)
    recs, first, nblock = [], True, -1
    for c in todo:
        if c["swap"]:
            nblock += 1
            continue
        tag = f"{c['block']}{c['block_ordinal']}"
        keys = P["block_keys"](c["block"], block_lofi)
        recs.append(
            record(
                c["name"],
                c["seed"],
                keys,
                job=f"dry1700s-blocks",
                arm="blocks",
                warm=c["warm"],
                first=first,
                fresh=c["first_after_key_change"],
                block=c["block"],
                ordinal=c["block_ordinal"],
                block_lofi=block_lofi,
                slow=(slow or {}).get(tag, 0.0),
                extra=20.0 if c["first_after_key_change"] else 0.0,
                load=10.0 + 5 * nblock,
                low_event=low_event,
                ok=(tag, c["seed"]) != not_ok,
                frames=(f"{hash_of(c['block'] + str(c['seed'])):016x}" * 4)[:64],
                latent=f"{hash_of(c['block'] + str(c['seed']) + 'l'):016x}"[:16],
            )
        )
        first = False
    with open(d / "results.jsonl", "w") as f:
        f.write(json.dumps({"job": "dry1700s-blocks", "note": "a line without call_s is not a clip"}) + "\n")
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return recs


def arm_of(label):
    return next(a for a in ARMS if label.endswith("-" + a))


def make_clips(out, tag, labels, stock=None):
    """Made-up clip-stage labels (one process each: a warm-up clip, then the seeds). `stock`: `same` gives the stock
    label the hashes of task 1693's stock (the same values as task 1686's), `diff` changes one frames hash."""
    known = {
        44: ("73e4c51f503360d3", "c126f1c4565da800"),
        42: ("f5dc2dd20023943c", "0c2afa7c3514daa5"),
        43: ("a73b953323c10b77", "271a81ad431ebe84"),
    }
    for label in labels:
        arm = arm_of(label)
        keys = P["ARM_KEYS"][arm]
        todo = P["plan_clips"]([f"w{CASE}-s{SEEDS[0]}"] + [f"{CASE}-s{s}" for s in SEEDS], label, {6})
        d = Path(out) / label
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "results.jsonl", "w") as f:
            for i, c in enumerate(todo):
                lat = fr = None
                if arm == "stock" and stock:
                    lat, fr = known[c["seed"]][0], (known[c["seed"]][1] + "0123456789abcdef" * 3)
                    if stock == "diff" and c["seed"] == 42:
                        fr = "f" + fr[1:] if fr[0] != "f" else "e" + fr[1:]
                r = record(
                    c["name"],
                    c["seed"],
                    keys,
                    job=f"{tag}-{arm}",
                    arm=arm,
                    warm=c["warm"],
                    first=i == 0,
                    extra=20.0 if i == 0 else 0.0,
                    latent=lat,
                    frames=fr,
                )
                f.write(json.dumps(r) + "\n")
                if not c["warm"]:
                    (d / f"{c['name']}.json").write_text(json.dumps(r, indent=1) + "\n")


FAILS = []


def check(what, cond, got=None):
    print(f"{'ok  ' if cond else 'MISS'} {what}" + ("" if cond or got is None else f": got {got!r}"))
    if not cond:
        FAILS.append(what)


def run(*args):
    r = subprocess.run([sys.executable, "-I", "-B", *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def tests(scratch):
    plan_clips, expected, arm_refusal = P["plan_clips"], P["expected"], P["arm_refusal"]
    force_decision, sdpa_ok, block_keys, ARM_KEYS = P["force_decision"], P["sdpa_ok"], P["block_keys"], P["ARM_KEYS"]

    # -- the plan: block tokens, clip names, the block's first clip
    plan = blocks_plan("ABAD")
    todo = plan_clips(plan, "fl1700s-blocks", {6})
    names = [c["name"] for c in todo if not c["swap"]]
    check("plan: 4 block tokens and 13 clips", [bool(c["swap"]) for c in todo].count(True) == 4 and len(names) == 13)
    check(
        "plan: the warm-up clip is the first block's first clip", names[0] == f"fl1700s-blocks-a1-w{CASE}-s44", names[0]
    )
    check(
        "plan: clip names carry the block and its ordinal",
        names[1] == f"fl1700s-blocks-a1-{CASE}-s44"
        and names[4] == f"fl1700s-blocks-b1-{CASE}-s44"
        and names[7] == f"fl1700s-blocks-a2-{CASE}-s44"
        and names[12] == f"fl1700s-blocks-d1-{CASE}-s43",
        names,
    )
    check("plan: every name is one clip", len(set(names)) == len(names))
    clips = [c for c in todo if not c["swap"]]
    check(
        "plan: only a block's first clip is marked first after a key change",
        [i for i, c in enumerate(clips) if c["first_after_key_change"]] == [0, 4, 7, 10],
    )
    check(
        "plan: block and ordinal on each clip",
        [(c["block"], c["block_ordinal"]) for c in clips][3:8] == [("A", 1), ("B", 1), ("B", 1), ("B", 1), ("A", 2)],
    )
    flat = plan_clips([f"w{CASE}-s44", f"{CASE}-s44"], "fl1700a-lofi-56", {6})
    check(
        "plan: a clip stage's names have no block part",
        [c["name"] for c in flat] == [f"fl1700a-lofi-56-w{CASE}-s44", f"fl1700a-lofi-56-{CASE}-s44"],
    )
    todo_ef = plan_clips(["bE", f"w{CASE}-s44", f"{CASE}-s42", "bF", f"{CASE}-s44"], "fl1700s-blocks", {6})
    check(
        "plan: block tokens bE and bF are taken, clips named by the block",
        [c["name"] for c in todo_ef if not c["swap"]]
        == [f"fl1700s-blocks-e1-w{CASE}-s44", f"fl1700s-blocks-e1-{CASE}-s42", f"fl1700s-blocks-f1-{CASE}-s44"],
        [c["name"] for c in todo_ef],
    )
    for bad in ("bG", "b", "bAA", f"{CASE}-s49", "mos-n243-f5-t-s44"):
        try:
            plan_clips([bad], "x", {6})
            check(f"plan: token {bad} is refused", False)
        except AssertionError:
            check(f"plan: token {bad} is refused", True)

    # -- what each arm and block must show: (forwards at LoFi from 0, stage steps per forward)
    one, two = [6] * 6, [1] + [5] * 5
    want = {
        "stock": ([], one),
        "lofi-56": ([4, 5], one),
        "lofi-456": ([3, 4, 5], one),
        "lofi-3456": ([2, 3, 4, 5], one),
        "lofi-last": ([5], one),
        "lr23": ([], two),
        "lr23-lofi-56": ([4, 5], two),
        "lr23-lofi-last": ([5], two),
        "blocks": ([], one),
    }
    check("expected: the nine arms", {a: expected(k) for a, k in ARM_KEYS.items()} == want)
    check(
        "block keys: E and F by the pipeline's key (4,5,6 and 3,4,5,6), whatever the blocks' LoFi list",
        [block_keys(b, lf) for b in "EF" for lf in ("5,6", "6")]
        == [("4,5,6", "0", None, None)] * 2 + [("3,4,5,6", "0", None, None)] * 2,
    )
    check(
        "expected: blocks E F",
        [expected(block_keys(b, "5,6")) for b in "EF"] == [([3, 4, 5], one), ([2, 3, 4, 5], one)],
    )
    check(
        "expected: blocks A B C D with 5,6",
        [expected(block_keys(b, "5,6")) for b in "ABCD"] == [([], one), ([], two), ([4, 5], one), ([4, 5], two)],
    )
    check("expected: blocks C D with 6", [expected(block_keys(b, "6")) for b in "CD"] == [([5], one), ([5], two)])
    check(
        "block keys: C by the pipeline's key, D by the hook",
        block_keys("C", "5,6") == ("5,6", "0", None, None) and block_keys("D", "5,6") == (None, "1", "2/3", "5,6"),
    )

    # -- the hook's choice per forward (what `_before_denoise` reported, the stage's own step)
    f56 = P["lofi_list"]("5,6")
    check("force: the low-res stage (no canvas, 1 step) is never forced", not force_decision(f56, None, 1, 0))
    check(
        "force: full size after low-res (canvas, 5 steps): steps 3 and 4 are forwards 5 and 6",
        [force_decision(f56, (768, 1344), 5, s) for s in range(5)] == [False, False, False, True, True],
    )
    check(
        "force: the list 6 forces the last step only",
        [force_decision([6], (768, 1344), 5, s) for s in range(5)] == [False, False, False, False, True],
    )
    check(
        "force: a one-pass request (canvas, 6 steps) is never forced",
        not any(force_decision(f56, (768, 1344), 6, s) for s in range(6)),
    )
    check("force: no list, no force", not any(force_decision([], (768, 1344), 5, s) for s in range(5)))
    check("force: a stage with no report is not forced", not force_decision(f56, None, None, 4))

    # -- the check of a clip's forwards against its keys
    def lists(keys, lofi=None, stages=None):
        w, s = expected(keys)
        lofi = w if lofi is None else lofi
        return [[n, "LoFi" if n in lofi else None, None] for n in range(6)], [
            [n, 2, None, x, 0, False] for n, x in enumerate(stages or s)
        ]

    for arm, keys in ARM_KEYS.items():
        check(f"sdpa_ok: arm {arm} as asked", sdpa_ok(*lists(keys), keys))
    k = ARM_KEYS["lr23-lofi-56"]
    check("sdpa_ok: lr23-lofi-56 with no LoFi forward fails", not sdpa_ok(*lists(k, lofi=[]), k))
    check("sdpa_ok: lr23-lofi-56 with LoFi on forward 6 alone fails", not sdpa_ok(*lists(k, lofi=[5]), k))
    check("sdpa_ok: lr23-lofi-56 rendered in one pass fails", not sdpa_ok(*lists(k, stages=one), k))
    check(
        "sdpa_ok: stock with a LoFi forward fails", not sdpa_ok(*lists(ARM_KEYS["stock"], lofi=[5]), ARM_KEYS["stock"])
    )
    st, sg = lists(ARM_KEYS["lofi-56"])
    check("sdpa_ok: five forwards fail", not sdpa_ok(st[:5], sg[:5], ARM_KEYS["lofi-56"]))
    st[2][2] = "LoFi"
    check("sdpa_ok: a softmax @ V fidelity fails", not sdpa_ok(st, sg, ARM_KEYS["lofi-56"]))

    # -- the arm refusals
    def env(arm, **more):
        lofi, steps, scale, force = ARM_KEYS[arm]
        e = {
            "MINIMAX_H3_SDPA_LOFI_FORWARDS": lofi,
            "MINIMAX_H3_LOWRES_STEPS": steps,
            "MINIMAX_H3_LOWRES_SCALE": scale,
            "T1700_FORCE_LOFI": force,
            **more,
        }
        return {k: v for k, v in e.items() if v is not None}

    for arm in ARM_KEYS:
        if arm != "blocks":
            check(f"refusal: arm {arm} with its keys runs", arm_refusal(arm, env(arm), flat) is None)
    check(
        "refusal: blocks with its keys and a blocks plan runs",
        arm_refusal("blocks", env("blocks", T1700_BLOCK_LOFI="5,6"), todo) is None,
    )
    refused = [
        ("an unknown arm", "lofi-first", env("stock"), flat),
        ("lr23 with stock's keys", "lr23", env("stock"), flat),
        ("lr23-lofi-56 without the force", "lr23-lofi-56", env("lr23"), flat),
        (
            "lr23-lofi-56 with the pipeline's key too",
            "lr23-lofi-56",
            env("lr23-lofi-56", MINIMAX_H3_SDPA_LOFI_FORWARDS="5,6"),
            flat,
        ),
        ("lofi-56 with the list 6", "lofi-56", env("lofi-last"), flat),
        ("stock with a softmax @ V fidelity", "stock", env("stock", MINIMAX_H3_SDPA_PV_FIDELITY="LoFi"), flat),
        ("stock with a low-res upscale key", "stock", env("stock", MINIMAX_H3_LOWRES_UPSCALE="x"), flat),
        ("stock with a block token in its plan", "stock", env("stock"), todo),
        ("stock with the blocks key", "stock", env("stock", T1700_BLOCK_LOFI="5,6"), flat),
        ("blocks without its key", "blocks", env("blocks"), todo),
        ("blocks with the list 4", "blocks", env("blocks", T1700_BLOCK_LOFI="4"), todo),
        ("blocks with a clip before the first block", "blocks", env("blocks", T1700_BLOCK_LOFI="6"), flat + todo),
        ("a plan without a clip", "stock", env("stock"), []),
        ("an overlap token", "stock", env("stock"), plan_clips(["ov32", f"{CASE}-s44"], "x", {6})),
        ("a HyperFlow clip", "stock", env("stock"), plan_clips(["hmos-n243-f8-t-s44"], "x", {6})),
    ]
    for what, arm, e, t in refused:
        why = arm_refusal(arm, e, t)
        check(f"refusal: {what}", bool(why), why)

    # -- stockeq1700.py: equal, different, missing (1693's folder is not there: the kept prefixes are the reference)
    eq = scratch / "eq"
    for mode in ("same", "diff"):
        make_clips(eq / mode, "x", ["fl1700a-stock"], stock=mode)
    shutil.copytree(eq / "same", eq / "gone")
    (eq / "gone" / "fl1700a-stock" / f"fl1700a-stock-{CASE}-s43.json").unlink()
    for mode, rc, word in (("same", 0, "STOCK_EQUAL"), ("diff", 1, "STOCK_DIFFERENT"), ("gone", 2, "STOCK_MISSING")):
        got, text = run(
            HERE / "stockeq1700.py", eq / mode / "fl1700a-stock", "fl1700a-stock", CASE, eq / "no-1693", "fl1693a-stock"
        )
        check(f"stockeq: {mode} -> {word}, exit {rc}", got == rc and text.split("\n")[0] == word, (got, text[:200]))
        if mode == "diff":
            check(
                "stockeq: names the seed and the hash that differs",
                bool(re.search(r"^s42 frames DIFFERENT", text, re.M)) and len(re.findall(r" equal ", text)) == 5,
                text,
            )
        if mode == "same":
            check(
                "stockeq: both hashes of each seed are shown",
                len(re.findall(r"^s4[234] (latent|frames) equal", text, re.M)) == 6,
                text,
            )
    # -- stockeq1700.py with 1693's records there: latent, frames (full length) and audio are judged
    ref = eq / "ref" / "fl1693a-stock"
    ref.mkdir(parents=True)
    for s in SEEDS:
        shutil.copyfile(eq / "same" / "fl1700a-stock" / f"fl1700a-stock-{CASE}-s{s}.json", ref / f"fl1693a-stock-{CASE}-s{s}.json")
    got, text = run(HERE / "stockeq1700.py", eq / "same" / "fl1700a-stock", "fl1700a-stock", CASE, ref, "fl1693a-stock")
    check(
        "stockeq: 1693's record there -> latent, frames and audio equal on 3 seeds, frames at 64 hex",
        got == 0
        and text.split("\n")[0] == "STOCK_EQUAL"
        and len(re.findall(r"^s4[234] (latent|frames|audio) equal", text, re.M)) == 9
        and len(re.findall(r"^s4[234] (frames|audio) equal .*\(64 hex compared; from 1693's record\)", text, re.M)) == 6,
        (got, text),
    )
    shutil.copytree(eq / "same", eq / "aud")
    p = eq / "aud" / "fl1700a-stock" / f"fl1700a-stock-{CASE}-s44.json"
    r = json.loads(p.read_text())
    r["audio_sha256"] = "0" * 64
    p.write_text(json.dumps(r))
    got, text = run(HERE / "stockeq1700.py", eq / "aud" / "fl1700a-stock", "fl1700a-stock", CASE, ref, "fl1693a-stock")
    check(
        "stockeq: another audio hash on seed 44 -> STOCK_DIFFERENT, the seed and the hash named",
        got == 1
        and text.split("\n")[0] == "STOCK_DIFFERENT"
        and bool(re.search(r"^s44 audio DIFFERENT", text, re.M))
        and len(re.findall(r" equal ", text)) == 8,
        (got, text),
    )
    ref2 = eq / "ref2" / "fl1693a-stock"
    ref2.mkdir(parents=True)
    for s in SEEDS:
        r = json.loads((ref / f"fl1693a-stock-{CASE}-s{s}.json").read_text())
        del r["audio_sha256"]
        (ref2 / f"fl1693a-stock-{CASE}-s{s}.json").write_text(json.dumps(r))
    got, text = run(HERE / "stockeq1700.py", eq / "aud" / "fl1700a-stock", "fl1700a-stock", CASE, ref2, "fl1693a-stock")
    check(
        "stockeq: 1693's record without an audio hash -> audio shown, not judged",
        got == 0
        and text.split("\n")[0] == "STOCK_EQUAL"
        and not re.search(r"^s4[234] audio ", text, re.M)
        and len(re.findall(r"not judged \(a record has no audio_sha256\)", text)) == 3,
        (got, text),
    )

    # -- sec1700.py on a made-up blocks run: A B C D A B C D, block B2's dense forwards 16 ms slow, one clip not ok
    label = "fl1700s-blocks"
    arms = [f"{b}={label}/{label}-{b.lower()}" for b in "ABCD"]
    a, b, c, d = (
        PRE + 6 * DENSE,
        PRE + LOW + UP + 5 * DENSE,
        PRE + 4 * DENSE + 2 * LOFI,
        PRE + LOW + UP + 3 * DENSE + 2 * LOFI,
    )
    fixed = TEXT + AFTER + AUDIO + DECODE + REST
    for low_event in (True, False):
        out = scratch / ("sec6" if low_event else "sec5")
        make_blocks(out, label, "ABCDABCD", slow={"B2": 0.016}, not_ok=("D2", 43), low_event=low_event)
        rc, text = run(HERE / "sec1700.py", out, *arms, "--ab", out / "ab.jsonl")
        (out / "SEC.txt").write_text(text)
        n = "6 step events" if low_event else "no step event from the low-res forward"
        check(f"sec blocks ({n}): runs", rc == 0, text[-600:])
        check(f"sec blocks ({n}): 9 of 25 clips left out", "clips left out of the means (9 of 25):" in text)
        left = re.findall(r"^  (fl1700s-blocks-\S+): (.*)$", text, re.M)
        check(
            f"sec blocks ({n}): the warm-up clip is named",
            any("-a1-w" in x and "warm-up clip" in y for x, y in left),
            left,
        )
        check(
            f"sec blocks ({n}): the first clip of each later block is named",
            sorted(x.split("-")[2] for x, y in left if y == "first clip of its block")
            == ["a2", "b1", "b2", "c1", "c2", "d1", "d2"],
            left,
        )
        check(
            f"sec blocks ({n}): the clip that is not ok is named",
            any(x.endswith("-d2-" + CASE + "-s43") and "not confirmed" in y for x, y in left),
            left,
        )
        means = dict(re.findall(r"^([A-D]) +n=\d+ call (\d+\.\d+) ", text, re.M))
        wantm = {"A": a + fixed, "B": b + fixed + 5 * 0.016 / 2, "C": c + fixed, "D": d + fixed}
        check(
            f"sec blocks ({n}): the arms' mean clip seconds",
            {k: float(v) for k, v in means.items()} == {k: round(v, 3) for k, v in wantm.items()},
            means,
        )
        nn = dict(re.findall(r"^([A-D]) +n=(\d+) call", text, re.M))
        check(f"sec blocks ({n}): steady clips per arm 5 4 4 3", nn == {"A": "5", "B": "4", "C": "4", "D": "3"}, nn)
        sav = dict(re.findall(r"^  ([B-D]) +\S+ against \S+ saves ([+-]\d+\.\d+) s", text, re.M))
        check(
            f"sec blocks ({n}): the saving against A",
            {k: float(v) for k, v in sav.items()} == {k: round(wantm["A"] - wantm[k], 3) for k in "BCD"},
            sav,
        )
        check(f"sec blocks ({n}): the saving over the same seeds", "same seeds:" in text and "[42, 43]" in text)
        rows = re.findall(r"^  ([A-D][12]) +([A-D]) +(\d+) +(\d+) +(\d+\.\d+) \(.*?\) +(\d+\.\d+) \(", text, re.M)
        check(
            f"sec blocks ({n}): 8 block rows in the order run",
            [r[0] for r in rows] == ["A1", "B1", "C1", "D1", "A2", "B2", "C2", "D2"],
            rows,
        )
        check(
            f"sec blocks ({n}): clips and steady clips per block",
            [(r[2], r[3]) for r in rows] == [("4", "3")] + [("3", "2")] * 6 + [("3", "1")],
            rows,
        )
        check(
            f"sec blocks ({n}): the host load per block",
            [float(r[5]) for r in rows] == [10.0 + 5 * i for i in range(8)],
            rows,
        )
        per = dict(re.findall(r"^  ([A-D][12]) +n=\d+  (.*?)  \| ", text, re.M))
        kinds = {k: "".join(re.findall(r" ([dLr?])(?= |$)", " " + v)) for k, v in per.items()}
        check(
            f"sec blocks ({n}): each block's forwards by kind",
            kinds
            == {
                "A1": "dddddd",
                "A2": "dddddd",
                "B1": "rddddd",
                "B2": "rddddd",
                "C1": "ddddLL",
                "C2": "ddddLL",
                "D1": "rdddLL",
                "D2": "rdddLL",
            },
            kinds,
        )
        first = per.get("B1", "").split()[0] if per.get("B1") else ""
        check(
            f"sec blocks ({n}): the low-res forward is " + ("timed" if low_event else "not timed (-)"),
            (first == f"{LOW:.4f}") if low_event else (first == "-"),
            first,
        )
        check(f"sec blocks ({n}): a LoFi forward's seconds", f"{LOFI:.4f} L" in per.get("C1", ""), per.get("C1"))
        check(
            f"sec blocks ({n}): block B2 is over 10 ms, and it alone",
            bool(re.search(r"^dense forwards over 10 ms from A's: B2$", text, re.M)),
            re.findall(r"^dense forwards over.*$", text, re.M),
        )
        check(
            f"sec blocks ({n}): B2's line says +16.0 ms",
            bool(re.search(r"^  B2 .*: \+16\.0 ms .*OVER 10 ms", text, re.M)),
        )
        split = re.search(
            r"^C +n=4 call \S+ \(spread \S+\) text (\S+) picture (\S+) set-up (\S+) forwards (\S+) after (\S+) audio (\S+) decode (\S+) rest (\S+) ",
            text,
            re.M,
        )
        check(
            f"sec blocks ({n}): the split of arm C, residue named rest",
            bool(split)
            and [float(x) for x in split.groups()]
            == [TEXT, 0.0, PRE, round(4 * DENSE + 2 * LOFI, 3), AFTER, AUDIO, DECODE, REST],
            split and split.groups(),
        )
        splitb = re.search(
            r"^D +n=3 call \S+ \(spread \S+\) text \S+ picture \S+ set-up (\S+) forwards (\S+) ", text, re.M
        )
        wb = (PRE + UP, LOW + 3 * DENSE + 2 * LOFI) if low_event else (PRE + UP + LOW, 3 * DENSE + 2 * LOFI)
        check(
            f"sec blocks ({n}): arm D's set-up and forwards",
            bool(splitb) and [float(x) for x in splitb.groups()] == [round(x, 3) for x in wb],
            splitb and splitb.groups(),
        )
        check(f"sec blocks ({n}): one job", "one job" in text and "MIXED" not in text)
        check(
            f"sec blocks ({n}): equal clips inside an arm are said",
            "A s42: its 2 blocks (A1 A2) gave equal latent, frames and audio" in text,
        )
        ab = [json.loads(x) for x in open(out / "ab.jsonl")]
        check(
            f"sec blocks ({n}): the --ab file has 25 records, 16 timed",
            len(ab) == 25 and sum(r["kind"] == "timed" for r in ab) == 16 and {r["arm"] for r in ab} == set("ABCD"),
            len(ab),
        )
        check(
            f"sec blocks ({n}): --ab stage steps",
            {tuple(r.get("stage_steps") or ()) for r in ab} == ({(6,), (1, 5)} if low_event else {(6,), (5,)}),
            {tuple(r.get("stage_steps") or ()) for r in ab},
        )

    # -- sec1700.py on a made-up blocks run of this task's letters: A C E F A C E F
    out = scratch / "secef"
    make_blocks(out, label, "ACEFACEF")
    rc, text = run(HERE / "sec1700.py", out, *[f"{x}={label}/{label}-{x.lower()}" for x in "ACEF"], "--ab", out / "ab.jsonl")
    (out / "SEC.txt").write_text(text)
    check("sec blocks A C E F: runs", rc == 0, text[-600:])
    check("sec blocks A C E F: 8 of 25 clips left out", "clips left out of the means (8 of 25):" in text)
    wantm = {
        "A": a + fixed,
        "C": c + fixed,
        "E": PRE + 3 * DENSE + 3 * LOFI + fixed,
        "F": PRE + 2 * DENSE + 4 * LOFI + fixed,
    }
    means = dict(re.findall(r"^([A-F]) +n=\d+ call (\d+\.\d+) ", text, re.M))
    check(
        "sec blocks A C E F: the arms' mean clip seconds",
        {k: float(v) for k, v in means.items()} == {k: round(v, 3) for k, v in wantm.items()},
        means,
    )
    sav = dict(re.findall(r"^  ([B-F]) +\S+ against \S+ saves ([+-]\d+\.\d+) s", text, re.M))
    check(
        "sec blocks A C E F: the saving against A (E 3 forwards, F 4 forwards at LoFi)",
        {k: float(v) for k, v in sav.items()} == {k: round(wantm["A"] - wantm[k], 3) for k in "CEF"},
        sav,
    )
    per = dict(re.findall(r"^  ([A-F][12]) +n=\d+  (.*?)  \| ", text, re.M))
    kinds = {k: "".join(re.findall(r" ([dLr?])(?= |$)", " " + v)) for k, v in per.items()}
    check(
        "sec blocks A C E F: each block's forwards by kind",
        kinds
        == {f"{x}{i}": k for x, k in (("A", "dddddd"), ("C", "ddddLL"), ("E", "dddLLL"), ("F", "ddLLLL")) for i in (1, 2)},
        kinds,
    )
    check(
        "sec blocks A C E F: no block's dense forwards are over 10 ms",
        bool(re.search(r"^dense forwards over 10 ms from A's: none$", text, re.M)),
        re.findall(r"^dense forwards over.*$", text, re.M),
    )

    # -- a blocks run that was cut short after block B1, and the list 6
    out = scratch / "cut"
    make_blocks(out, label, "AB", block_lofi="6")
    rc, text = run(HERE / "sec1700.py", out, *arms)
    check(
        "sec blocks cut short: runs, C and D have no steady clip",
        rc == 0
        and bool(re.search(r"^C +no steady clip", text, re.M))
        and bool(re.search(r"^  B +\S+ against", text, re.M)),
        text[-400:],
    )

    # -- sec1700.py on clip stages: one job, and a base from another job
    out = scratch / "clips"
    make_clips(out, "dry1700a", ["fl1700a-stock", "fl1700a-lofi-56"])
    make_clips(out, "dry1700b", ["fl1700b-lr23", "fl1700b-lr23-lofi-56"])
    rc, text = run(HERE / "sec1700.py", out, "B=fl1700a-stock", "LOFI56=fl1700a-lofi-56")
    check(
        "sec clip stage: runs, one job, the warm-up clips left out",
        rc == 0 and "one job" in text and "(2 of 8)" in text,
        text[-400:],
    )
    m = re.search(r"^  LOFI56 +(\S+) against (\S+): saves ([+-]\S+) s", text, re.M)
    check(
        "sec clip stage: LoFi on forwards 5 and 6 saves 0.640 s",
        bool(m) and float(m.group(3)) == round(2 * (DENSE - LOFI), 3),
        m and m.groups(),
    )
    check(
        "sec clip stage: no dense forward over 10 ms",
        bool(re.search(r"^dense forwards over 10 ms from B's: none$", text, re.M)),
    )
    rc, text = run(HERE / "sec1700.py", out, "B=fl1700a-stock", "LR23=fl1700b-lr23", "LR23LOFI56=fl1700b-lr23-lofi-56")
    check("sec clip stage: a base of another job is said (MIXED)", rc == 0 and "MIXED" in text, text[-400:])
    m = re.search(r"^  LR23LOFI56 +(\S+) against (\S+): saves ([+-]\S+) s", text, re.M)
    check(
        "sec clip stage: two-thirds first forward with LoFi on 5 and 6 saves 1.590 s",
        bool(m) and float(m.group(3)) == round(DENSE - LOW - UP + 2 * (DENSE - LOFI), 3),
        m and m.groups(),
    )


def main(argv):
    if argv[:1] == ["--make-blocks"]:
        make_blocks(argv[1], argv[2], "".join(argv[3:]).replace(" ", "") or "ABCDABCD")
        return 0
    if argv[:1] == ["--make-clips"]:
        make_clips(argv[1], argv[2], argv[3:])
        return 0
    if argv[:1] == ["--make-stock"]:
        make_clips(argv[1], "dry1700a", [argv[2]], stock=argv[3])
        return 0
    scratch = Path(argv[0]) if argv else HERE.parent.parent / "tmp" / "selftest1700"
    if scratch.name != "selftest1700":
        print(f"the scratch folder's last part must be selftest1700, not {scratch}")
        return 2
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    tests(scratch)
    print(f"SELFTEST1700 {'all ok' if not FAILS else 'MISS: ' + '; '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
