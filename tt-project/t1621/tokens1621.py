"""Task 1611, CPU only: packed token count of the 72 Flash shapes serving offers (12 lengths x 6 sizes), for a
request from text, with a start picture and with first + last pictures, and the ladder rung each pads to with
Flash's own rungs on (default) and off (MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load), at an ltx-rt commit.

No device, no model load. It runs the tip's own code: policy.py (lengths, sizes, frames, prompt cap) and packing.py
(canvas, latent counts, packed length) loaded by file; from pipeline_minimax_h3.py the 4x8 ladder, `select_bucket`
and `_ladder_with_floor_rungs`; from pipeline_minimax_h3_flash.py the rung tables, `_own_rungs`,
`_table_floor_rungs`, `_own_ladder_rungs` and `_request_ladder`, taken as source by `ast` and run on a stand-in
object with the fields they read (task t2va, TP 4, SP 8, the bucketed path on a Blackhole mesh). The model's
tokenizer counts the prompt (t2va: the prompt as given, no template, no special tokens) and the picture label.

Run: fasth3-cpu python tokens1611.py <tree> <out dir>   (tree = a copy of the commit's four files)
"""
import ast
import importlib.util
import json
import math
import os
import sys
import textwrap
import types
from pathlib import Path

TREE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
H3 = TREE / "models/tt_dit/pipelines/minimax_h3"
MODEL = Path("/home/smarton/models/minimax-h3")
HERE = Path(__file__).resolve().parent
SERVING_MAX_PROMPT_CHARS = 8000  # /home/smarton/sulphur/ltx-server/ltx_server/config.py:70 MAX_PROMPT_CHARS
KEY = ("t2va", 4, 8)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tree_modules():
    pkg = "models.tt_dit.pipelines.minimax_h3"
    for i in range(1, len(pkg.split(".")) + 1):
        name = ".".join(pkg.split(".")[:i])
        m = types.ModuleType(name)
        m.__path__ = [str(TREE / name.replace(".", "/"))]
        sys.modules[name] = m
    packing = load(H3 / "packing.py", pkg + ".packing")
    policy = load(H3 / "policy.py", pkg + ".policy")
    return packing, policy


def source(path, names):
    """Source of module-level assignments, functions and methods called `names`, dedented, in file order."""
    text = path.read_text()
    found = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, (ast.FunctionDef, ast.Assign)):
            name = node.name if isinstance(node, ast.FunctionDef) else getattr(node.targets[0], "id", None)
            if name in names and name not in found:
                found[name] = textwrap.dedent(ast.get_source_segment(text, node, padded=True))
    assert set(found) == set(names), (path.name, set(names) - set(found))
    return found


def tree_ladder_code():
    """A class with the tip's own ladder methods (Flash's over the base's), and `select_bucket`."""
    base = source(
        H3 / "pipeline_minimax_h3.py", {"MINIMAX_H3_BUCKET_LADDER_4X8", "select_bucket", "_ladder_with_floor_rungs"}
    )
    flash = source(
        H3 / "pipeline_minimax_h3_flash.py",
        {
            "FLASH_TABLE_FLOOR_RUNGS",
            "FLASH_TEXT_RUNGS",
            "FLASH_TEXT_RUNG_MIN_TOKENS",
            "TABLE_FLOOR_FLAG",
            "_own_rungs",
            "_table_floor_rungs",
            "_own_ladder_rungs",
            "_request_ladder",
        },
    )
    from typing import Sequence

    ns = {"os": os, "Sequence": Sequence, "is_blackhole": lambda: True, "MiniMaxH3Pipeline": object}
    for name in ("MINIMAX_H3_BUCKET_LADDER_4X8", "select_bucket"):
        exec(base[name], ns)
    for name in (
        "FLASH_TABLE_FLOOR_RUNGS",
        "FLASH_TEXT_RUNGS",
        "FLASH_TEXT_RUNG_MIN_TOKENS",
        "TABLE_FLOOR_FLAG",
        "_own_rungs",
    ):
        exec(flash[name], ns)
    methods = {}
    for src in (
        base["_ladder_with_floor_rungs"],
        flash["_table_floor_rungs"],
        flash["_own_ladder_rungs"],
        flash["_request_ladder"],
    ):
        exec(src, ns, methods)
    cls = type("FlashLadder", (), methods)
    return ns, cls


def pipeline(ns, cls, floor_on):
    """The stand-in with its ladder built as MiniMaxH3Pipeline.__init__ builds it (line 1128 at a29b7b89691c)."""
    if floor_on:
        os.environ.pop(ns["TABLE_FLOOR_FLAG"], None)
    else:
        os.environ[ns["TABLE_FLOOR_FLAG"]] = "0"
    p = cls()
    p.task, p.tp_factor, p.sp_factor, p.bucket_denoise = *KEY, True
    p.bucket_ladder = p._ladder_with_floor_rungs(tuple(ns["MINIMAX_H3_BUCKET_LADDER_4X8"]))
    return p


def rung(ns, cls, floor_on, tokens, anchors):
    p = pipeline(ns, cls, floor_on)  # the flag is read at each call: keep it set while the ladder is asked
    return ns["select_bucket"](tokens, p._request_ladder(anchors, tokens))


def main():
    packing, policy = tree_modules()
    ns, cls = tree_ladder_code()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL), subfolder="tokenizer")
    count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    cases = json.loads(Path("/home/smarton/fasth3/tt-metal/tt-project/t1526/cases1526.json").read_text())
    prompts = {k: count(v["video_prompt"]) for k, v in cases.items()}
    short = prompts["mo"]  # 89 tokens: the prompt of tasks 1526, 1584 and 1603
    cap = policy.MINIMAX_H3_MAX_TEXT_TOKENS  # the tree refuses a longer prompt (pipeline_minimax_h3.py:1603)
    # What serving's own cap of 8000 characters is in tokens for plain English: its longest test prompt repeated.
    longest = max((v["video_prompt"] for v in cases.values()), key=len)
    english = count(((longest + " ") * (SERVING_MAX_PROMPT_CHARS // len(longest) + 1))[:SERVING_MAX_PROMPT_CHARS])
    label = count("<Picture 1>: ")
    assert label == count("<Picture 2>: ")
    vae = json.loads((MODEL / "vae/config.json").read_text())
    ratio = math.prod(vae["spatial_downsample_factors"])
    patch = json.loads(Path("/home/smarton/fasth3/data/flash/fl2va_bf16/config.json").read_text())["patch_size"]
    ladder_off = pipeline(ns, cls, False).bucket_ladder
    ladder_on = pipeline(ns, cls, True).bucket_ladder
    own = sorted(set(ladder_on) - set(ladder_off))
    floor, text_rungs = ns["FLASH_TABLE_FLOOR_RUNGS"][KEY], ns["FLASH_TEXT_RUNGS"][KEY]
    assert own == sorted(floor + text_rungs), (own, floor, text_rungs)

    kinds = {"text": (), "start": ("first",), "firstlast": ("first", "last")}
    rows = []
    for s in policy.MINIMAX_H3_DURATIONS_S:
        frames = policy.get_num_frames(s)
        lat, aud = packing.video_latent_num_frames(frames), packing.audio_latent_num_frames(frames)
        for aw, ah in policy.MINIMAX_H3_ASPECT_RATIOS:
            height, width = packing.resolve_canvas_size(aw, ah)
            per = (height // ratio // patch[1]) * (width // ratio // patch[2])
            # A picture in the prompt: its label, <|vision_start|>, one <|image_pad|> per merged 32x32 patch of the
            # canvas-sized picture, <|vision_end|> (pipeline_minimax_h3.py:1592-1597), and one block of VAE rows.
            pic = label + 2 + (height // 32) * (width // 32)
            for kind, anchors in kinds.items():
                base = packing.packed_sequence_length(len(anchors) * pic, aud, lat * per, len(anchors) * per)
                r = dict(seconds=s, frames=frames, size=f"{width}x{height}", ratio=f"{aw}:{ah}", kind=kind, base=base)
                for name, n in (("short", short), ("max", cap)):
                    t = base + n
                    r[name] = dict(tokens=t, on=rung(ns, cls, True, t, anchors), off=rung(ns, cls, False, t, anchors))
                # Every prompt length the tree accepts: where the on rung differs from the off rung.
                wins = {}
                for n in range(1, cap + 1):
                    on, off = rung(ns, cls, True, base + n, anchors), rung(ns, cls, False, base + n, anchors)
                    if on != off:
                        w = wins.setdefault(on, [n, n, off])
                        assert w[2] == off and n == w[1] + (n != w[0]), (r, n)
                        w[1] = n
                r["windows"] = {str(k): v for k, v in wins.items()}
                rows.append(r)

    def find(s, size, kind):
        return next(r for r in rows if (r["seconds"], r["size"], r["kind"]) == (s, size, kind))

    # Device logs: `packed sequence N -> bucket R` of tasks 1560 (15 s text, mo), 1574 (10 s text, ex4) and 1488/1575
    # (10 s first + last, ex4) at 1344x768.
    checks = [
        (find(15, "1344x768", "text")["base"] + prompts["mo"], 109151, 109568),
        (find(15, "1344x768", "text")["base"] + prompts["ex4"], 109318, 109568),
        (find(10, "1344x768", "text")["base"] + prompts["ex4"], 73642, 73728),
        (find(10, "1344x768", "firstlast")["base"] + prompts["ex4"], 77690, 77824),
    ]
    for (got, want, want_rung), anchors in zip(checks, ((), (), (), ("first", "last"))):
        assert got == want and rung(ns, cls, True, got, anchors) == want_rung, (got, want, want_rung)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(
        prompt_tokens=prompts,
        short=short,
        tree_cap=cap,
        serving_chars=SERVING_MAX_PROMPT_CHARS,
        english_8000_chars=english,
        label=label,
        ladder_off=ladder_off,
        ladder_on=ladder_on,
        floor_rungs=floor,
        text_rungs=text_rungs,
        checks=checks,
    )
    (OUT / "shapes72.json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=1) + "\n")
    print(json.dumps(meta))
    for r in rows:
        if r["windows"]:
            print(r["seconds"], r["size"], r["kind"], "base", r["base"], r["windows"])
    same = [r for r in rows if r["kind"] == "start" and (r["windows"] or r["short"]["on"] != r["short"]["off"])]
    print("start-picture shapes whose rung differs on against off:", len(same))


if __name__ == "__main__":
    main()
