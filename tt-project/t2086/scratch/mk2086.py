#!/usr/bin/env python3
"""Task 2086: build drive2086.py and job2086.sh from task 2082's Flash kit (driveF2082.py, jobF2082.sh).
Only the names, the arm table and the reference kinds per arm change. Every edit must hit exactly once."""
from pathlib import Path

K = Path("/home/smarton/fasth3/tt-metal/tt-project/t2082")
T = Path("/home/smarton/fasth3/tt-metal/tt-project/t2086")


def sub(text, old, new, n=1):
    assert text.count(old) == n, (old[:60], text.count(old))
    return text.replace(old, new)


d = (K / "driveF2082.py").read_text().replace("2082", "2086").replace("flash-swap", "flash-scene")
d = sub(d, '"/home/smarton/fasth3/data/t2086/in"', '"/home/smarton/fasth3/data/t2082/in"')
a0 = d.index("ARMS = {")
a1 = d.index("}\n", d.index('"Q5":', a0)) + 2
arms = '''MAN = Path(os.environ.get("T2086_MAN", "/home/smarton/fasth3/data/flash-voice-authors/in/voice"))  # the man scene
MANS = dict(first=MAN / "first.png", last=MAN / "last.png", voice=MAN / "voice.wav", prompt=MAN / "prompt.txt")
_PICS_MAN = dict(first=MANS["first"], last=MANS["last"])
_FL = ("first", "last", "voice")  # job 432's form: start + last picture and the voice
_PL = ("plain", "voice")  # the authors' form: one plain picture reference (the arm's first picture) and the voice
ARMS = {  # pictures x prompt, in job 432's form and in the authors' form; the voice is the same file in every arm
    "J": (J432, "job 432's request unchanged (hedgehog pictures, two-speaker prompt)", _FL),
    "M": (MANS, "the man scene: its start + last pictures and its prompt", _FL),
    "HM": ({**J432, "prompt": MANS["prompt"]}, "job 432's pictures with the man scene's prompt", _FL),
    "MK": ({**MANS, "prompt": K1785["prompt"]}, "the man's pictures with task 1785's one-speaker hedgehog-scene prompt", _FL),
    "PM": (MANS, "plain picture + voice: the man's picture and prompt", _PL),
    "PHK": ({**J432, "prompt": K1785["prompt"]}, "plain picture + voice: job 432's start picture, task 1785's one-speaker prompt", _PL),
    "PHM": ({**J432, "prompt": MANS["prompt"]}, "plain picture + voice: job 432's start picture, the man scene's prompt", _PL),
    "PMK": ({**MANS, "prompt": K1785["prompt"]}, "plain picture + voice: the man's picture, task 1785's one-speaker prompt", _PL),
}
'''
d = d[:a0] + arms + d[a1:]
d = sub(d, '        "last": lambda: MiniMaxH3Reference(image=last, anchor="last"),\n',
        '        "last": lambda: MiniMaxH3Reference(image=last, anchor="last"),\n'
        '        "plain": lambda: MiniMaxH3Reference(image=first),  # no anchor: a plain picture reference\n')
d = sub(d, "    paths, what = ARMS[arm]\n", "    paths, what, kinds = ARMS[arm]\n")
d = sub(d, 'refs = _refs(first, last, paths["voice"])', 'refs = _refs(first, last, paths["voice"], kinds)')
i = d.index('"prompt_chars": len(prompt),')
d = d[:i] + sub(d[i:i + 200], '"references": list(REFS_432),', '"references": list(kinds),') + d[i + 200:]
(T / "drive2086.py").write_text(d)

j = (K / "jobF2082.sh").read_text().replace("2082", "2086").replace("flash-swap", "flash-scene").replace("jobF2086", "job2086")
j = sub(j, "^(J|K|P|L|V|E|Kp|Kl|Ke|Q[1-5]):[0-9]+$", "^(J|M|HM|MK|PM|PHK|PHM|PMK):[0-9]+$")
j = sub(j, "is not arm:seed of J K P L V E Kp Kl Ke Q1-Q5", "is not arm:seed of J M HM MK PM PHK PHM PMK")
j = sub(j, "IN=$Q/in; FX=", "IN=/home/smarton/fasth3/data/t2082/in; MAN=/home/smarton/fasth3/data/flash-voice-authors/in/voice; FX=")
j = sub(j, "DRV=$D/driveF2086.py", "DRV=$D/drive2086.py")
j = sub(j, "$IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/voice-m6p4.wav $IN/prompt-1785.txt",
        "$IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/prompt-1785.txt $MAN/first.png $MAN/last.png $MAN/voice.wav $MAN/prompt.txt")
j = sub(j, "export T2086_OUT=$O T2086_IN=$IN", "export T2086_OUT=$O T2086_IN=$IN T2086_MAN=$MAN")
(T / "job2086.sh").write_text(j)
print("ok", len(d), len(j))
