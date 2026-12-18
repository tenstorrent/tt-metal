"""Task 2082: writes driveS2082.py from task 2080's driveA2080.py (HyperFlow 8 on the hedgehog first + last + voice
request), with the request's inputs chosen per clip from an arm table. Nothing else of the driver changes."""
import re, sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
n_total = [0]


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:60], src.count(old))
    src = src.replace(old, new)
    n_total[0] += 1


src = src.replace("T2080", "T2082").replace("t2080", "t2082").replace("test_a2080", "test_s2082")
sub('"""Task 2080, job A:', '"""Task 2082: task 2080\'s job A driver with the request inputs chosen per clip (see ARMS). Task 2080, job A:')
sub('MODEL = os.environ.get("T2082_MODEL", "hf")\nassert MODEL in ("hf", "lx"), MODEL',
    'MODEL = os.environ.get("T2082_MODEL", "hf")\nassert MODEL == "hf", MODEL')
sub('IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/flash-fl-voice-packet/fixture"))',
    'IN = Path(os.environ.get("T2082_IN", "/home/smarton/fasth3/data/t2082/in"))  # task 1785\'s inputs, the lowered voice\n'
    'FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")  # job 432\'s inputs')
sub('SEEDS = [int(s) for s in (os.environ.get("T2082_SEEDS") or KIND["seeds"]).split(",") if s]',
    '''J432 = dict(first=FX / "anchor-first.png", last=FX / "anchor-last.png", voice=FX / "voice.wav", prompt=FX / "prompt-served.txt")
K1785 = dict(first=IN / "ex4-first.png", last=IN / "ex4-last.png", voice=IN / "voiceA.wav", prompt=IN / "prompt-1785.txt")
_PICS_1785 = dict(first=K1785["first"], last=K1785["last"])
_PICS_432 = dict(first=J432["first"], last=J432["last"])
ARMS = {  # one request input changed at a time, from each side
    "J": (J432, "job 432's request unchanged"),
    "K": (K1785, "task 1785's request as it was"),
    "P": ({**J432, "prompt": K1785["prompt"]}, "job 432's request, only the prompt swapped to task 1785's (one speaker)"),
    "L": ({**J432, "voice": IN / "voice-m6p4.wav"}, "job 432's request, only voice.wav lowered by 6.4 dB"),
    "V": ({**J432, "voice": K1785["voice"]}, "job 432's request, only the voice file swapped to task 1785's (voice A)"),
    "E": ({**J432, **_PICS_1785}, "job 432's request, only the two pictures swapped to task 1785's encode"),
    "Kp": ({**K1785, "prompt": J432["prompt"]}, "task 1785's request, only the prompt swapped to job 432's (two speakers)"),
    "Kl": ({**K1785, "voice": J432["voice"]}, "task 1785's request, only the voice swapped to job 432's voice.wav"),
    "Ke": ({**K1785, **_PICS_432}, "task 1785's request, only the two pictures swapped to job 432's encode"),
}
# a clip is (arm, seed); T2082_CLIPS = "K:42,P:42,..."
SEEDS = [(c.split(":")[0], int(c.split(":")[1])) for c in os.environ.get("T2082_CLIPS", "K:42").split(",") if c]
assert all(a in ARMS for a, _ in SEEDS), SEEDS''')
sub('INPUTS = {"first": "anchor-first.png", "last": "anchor-last.png", "voice": "voice.wav", "prompt": "prompt-served.txt"}\n', '')
sub('def _refs(first, last):', 'def _refs(first, last, voice):')
sub('decode_reference_audio(str(IN / INPUTS["voice"]))', 'decode_reference_audio(str(voice))')
sub('def _name(seed):\n    return f"{KIND[\'prefix\']}-s{seed}"', 'def _name(seed):  # seed is a clip here: (arm, seed)\n    return f"hf8-swap-{seed[0]}-s{seed[1]}"')
sub('    r = _render(pipeline, prompt, pics, refs, seed)', '    r = _render(pipeline, prompt, pics, refs, seed[1])')
sub('''            "request": "job 432's (first + last picture + voice)" if MODEL == "hf" else "job 432's without the voice",
            "seed": seed,''', '''            "arm": seed[0],
            "request": ctx["request"],
            "seed": seed[1],''')
sub('keys = "name seed job', 'keys = "name arm seed job')
sub('''    inputs = {k: _file_pin(IN / v) for k, v in INPUTS.items() if MODEL == "hf" or k != "voice"}
    prompt = (IN / INPUTS["prompt"]).read_text().strip()
    first = Image.open(IN / INPUTS["first"]).convert("RGB")
    last = Image.open(IN / INPUTS["last"]).convert("RGB")
    # the fixture's pictures are 1344x768 already, so no fit runs (the pipeline's own fit would not change them)
    assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
''', '''    inputs = {a: {k: _file_pin(v) for k, v in ARMS[a][0].items()} for a in sorted({a for a, _ in SEEDS})}
    for a, pins_ in inputs.items():
        assert all(p["sha256"] for p in pins_.values()), (a, pins_)
''')
sub('''        "pictures": {"size": list(first.size), "fit": "none: both are 1344x768 as stored"},
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
''', '''        "pictures": {"size": [WIDTH, HEIGHT], "fit": "none: both are 1344x768 as stored"},
''')
sub('"seeds": SEEDS, "todo": todo,', '"clips": [list(c) for c in SEEDS], "todo": [list(c) for c in todo],')
sub('''    refs = _refs(first, last) if MODEL == "hf" else None
    state = {"calls": 0, "last_s": 60.0}
    for seed in todo:
        _clip(pipeline, seed, prompt, (first, last), refs, ctx, state)
''', '''    state = {"calls": 0, "last_s": 60.0}
    for seed in todo:
        paths, what = ARMS[seed[0]]
        # both projects' prompt rule gives the same text here (no "Generated video:" marker in either file)
        prompt = Path(paths["prompt"]).read_text().split("Generated video:", 1)[-1].strip()
        first = Image.open(paths["first"]).convert("RGB")
        last = Image.open(paths["last"]).convert("RGB")
        # the pictures are 1344x768 already, so no fit runs (the pipeline's own fit would not change them)
        assert first.size == (WIDTH, HEIGHT) and last.size == (WIDTH, HEIGHT), (first.size, last.size)
        ctx.update(inputs=inputs[seed[0]], request=what, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        ctx["prompt_chars"] = len(prompt)
        refs = _refs(first, last, paths["voice"])  # the voice is decoded fresh for every clip (as drive1785.py)
        _clip(pipeline, seed, prompt, (first, last), refs, ctx, state)
''')
sub('            "prompt_sha256": ctx["prompt_sha256"],\n', '            "prompt_sha256": ctx["prompt_sha256"],\n            "prompt_chars": ctx["prompt_chars"],\n')
Path(sys.argv[2]).write_text(src)
print("patched", n_total[0], "places,", len(src.splitlines()), "lines")
