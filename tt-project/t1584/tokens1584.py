"""Task 1584, CPU only: packed token count of every Flash text shape the request policy accepts, with the
rung it picks before and after ltx-rt commit 632e733c6260 (text rung 109568 on the 4x8 ladder).

Uses the tip's own code: policy.py (durations, ratios, frames), packing.py (canvas, latent counts, packed
length), pipeline_minimax_h3.py's ladder constants and select_bucket, pipeline_minimax_h3_flash.py's rung
tables, and the model's tokenizer for the prompt (t2va: the verbatim prompt, no template, no special tokens).

Run: fasth3-cpu python tokens1584.py <tree> [prompt tokens ...]   (tree = a copy of the ltx-rt tip)
"""
import ast
import json
import sys
from pathlib import Path

TREE = Path(sys.argv[1])
H3 = TREE / "models/tt_dit/pipelines/minimax_h3"
sys.path.insert(0, str(TREE))
MODEL = Path("/home/smarton/models/minimax-h3")
HERE = Path(__file__).resolve().parent


def consts(path, names):
    """Module-level literal assignments, read without importing the module (it needs a device build)."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(out)
    assert not missing, f"{path.name}: {missing}"
    return out


def load(path, name):
    """One of the tip's pure-Python modules (policy.py, packing.py), loaded by file so the package's
    __init__ (which imports ttnn) does not run."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    src = (H3 / "policy.py").read_text()
    # policy.py imports from .packing: load packing first under the name policy asks for.
    pkg = "models.tt_dit.pipelines.minimax_h3"
    import types

    for i in range(1, len(pkg.split(".")) + 1):
        name = ".".join(pkg.split(".")[:i])
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(TREE / name.replace(".", "/"))]
            sys.modules[name] = m
    packing = load(H3 / "packing.py", pkg + ".packing")
    try:
        policy = load(H3 / "policy.py", pkg + ".policy")
        durations, ratios, get_num_frames = policy.MINIMAX_H3_DURATIONS_S, policy.MINIMAX_H3_ASPECT_RATIOS, policy.get_num_frames
        how = "policy.py imported"
    except Exception as e:  # policy needs more than packing: fall back to its literals and its two frame functions
        how = f"policy.py literals ({type(e).__name__}: {e})"
        ratios = consts(H3 / "policy.py", {"MINIMAX_H3_ASPECT_RATIOS"})["MINIMAX_H3_ASPECT_RATIOS"]
        durations = tuple(range(4, 16))
        assert "MINIMAX_H3_DURATIONS_S = tuple(range(4, 16))" in src

        def get_num_frames(s):
            n = round(s * packing.MINIMAX_H3_FPS)
            while n % packing.MINIMAX_H3_FRAMES_PER_CHUNK != packing.MINIMAX_H3_LATENTS_PER_CHUNK:
                n += 1
            return n

    pipe = consts(H3 / "pipeline_minimax_h3.py", set())
    text = (H3 / "pipeline_minimax_h3.py").read_text()
    ladders = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and "LADDER" in node.targets[0].id:
            try:
                ladders[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    flash = consts(H3 / "pipeline_minimax_h3_flash.py", {"FLASH_TABLE_FLOOR_RUNGS", "FLASH_TEXT_RUNGS"})
    vae = json.loads((MODEL / "vae/config.json").read_text())
    return packing, durations, ratios, get_num_frames, ladders, flash, vae, how


if __name__ == "__main__":
    import math

    packing, durations, ratios, get_num_frames, ladders, flash, vae, how = main()
    from transformers import AutoTokenizer

    cases = json.loads((HERE.parent / "t1526/cases1526.json").read_text())
    tok = AutoTokenizer.from_pretrained(str(MODEL), subfolder="tokenizer")
    prompts = {k: len(tok(v["video_prompt"], add_special_tokens=False)["input_ids"]) for k, v in cases.items()}
    text = prompts["mo"]  # the prompt task 1526 used first for its 15 s text cell
    ratio = math.prod(vae["spatial_downsample_factors"])  # the VAE's spatial compression: 16
    patch = json.loads(Path("/home/smarton/fasth3/data/flash/fl2va_bf16/config.json").read_text())["patch_size"]
    ladder = ladders["MINIMAX_H3_BUCKET_LADDER_4X8"]
    (rung,) = flash["FLASH_TEXT_RUNGS"][("t2va", 4, 8)]
    floor = flash["FLASH_TABLE_FLOOR_RUNGS"][("t2va", 4, 8)]
    before = ladder  # a text request skipped the first+last rungs before the commit as well
    now = tuple(sorted(set(ladder) | {rung}))
    lo = max(r for r in ladder if r < rung) + 1  # 103425
    pick = lambda n, lad: next(r for r in lad if r >= n)
    max_text = 3008  # policy.MINIMAX_H3_MAX_TEXT_TOKENS

    rows, out = [], []
    for s in durations:
        frames = get_num_frames(s)
        lat, aud = packing.video_latent_num_frames(frames), packing.audio_latent_num_frames(frames)
        for aw, ah in ratios:
            height, width = packing.resolve_canvas_size(aw, ah)
            per = (height // ratio // patch[1]) * (width // ratio // patch[2])
            base = packing.packed_sequence_length(0, aud, lat * per)
            n = base + text
            win = (max(1, lo - base), min(max_text, rung - base))  # prompt tokens that put the shape in range
            rows.append(dict(seconds=s, frames=frames, ratio=f"{aw}:{ah}", size=f"{width}x{height}", latent_frames=lat, rows_per_frame=per, audio_rows=aud * 2, base=base, tokens=n, rung_before=pick(n, before), rung_now=pick(n, now), in_range=lo <= n <= rung, prompt_window=list(win) if win[0] <= win[1] else None))
    anchor = next(r for r in rows if r["seconds"] == 15 and r["size"] == "1344x768")
    assert anchor["tokens"] == 109151, anchor  # the device log of task 1560: packed sequence 109151 -> bucket 109568
    out.append(f"Flash text (t2va) shapes on ltx-rt 632e733c6260, 4x8 mesh; prompt 'mo' of task 1526 = {text} tokens (ex4 {prompts['ex4']}, sc1 {prompts['sc1']}); {how}")
    out.append(f"tokens = prompt tokens + audio rows + latent frames x rows per frame; rung range of the commit: {lo}..{rung}; before: next rung {pick(lo, before)}")
    out.append(f"check: 15 s 1344x768 gives {anchor['tokens']}, the count in the device log of task 1560 (109151)")
    out.append("")
    out.append(f"{'s':>2} {'frames':>6} {'ratio':>5} {'size':>9} {'tokens':>7} {'rung before':>11} {'rung now':>8} {'in range':>8}  prompt tokens that put it in range (1..{max_text})")
    for r in rows:
        w = r["prompt_window"]
        out.append(f"{r['seconds']:>2} {r['frames']:>6} {r['ratio']:>5} {r['size']:>9} {r['tokens']:>7} {r['rung_before']:>11} {r['rung_now']:>8} {'YES' if r['in_range'] else 'no':>8}  {'-' if w is None else f'{w[0]}..{w[1]}'}")
    inr = [r for r in rows if r["in_range"]]
    reach = [r for r in rows if r["prompt_window"] and not r["in_range"]]
    out.append("")
    out.append("FIRST: in range with this prompt: " + "; ".join(f"{r['seconds']} s {r['size']} ({r['ratio']}) {r['tokens']}" for r in inr))
    out.append("in range only with a longer prompt: " + ("; ".join(f"{r['seconds']} s {r['size']} ({r['ratio']}) from {r['prompt_window'][0]} prompt tokens" for r in reach) or "none"))
    (HERE / "SHAPES.txt").write_text("\n".join(out) + "\n")
    (HERE / "shapes.json").write_text(json.dumps(dict(prompt_tokens=prompts, lo=lo, rung=rung, floor=floor, rows=rows), indent=1) + "\n")
    print("\n".join(o for o in out if not o[:2].strip().isdigit() or " YES" in o or o.rstrip()[-1] != "-"))
