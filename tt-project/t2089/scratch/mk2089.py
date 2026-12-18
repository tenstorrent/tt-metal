#!/usr/bin/env python3
"""Task 2089: build the kit (drive2089.py, job2089.sh, chain2089.sh, blx04-submit.sh, env2089.yaml, the four prompt
files) from task 2086's Flash kit. Only the names, the arm table and the prompt files change. Every edit must hit
exactly once. Usage: mk2089.py (writes tt-project/t2089 and /home/smarton/fasth3/data/t2089/in)."""
import hashlib
from pathlib import Path

K = Path("/home/smarton/fasth3/tt-metal/tt-project/t2086")
T = Path("/home/smarton/fasth3/tt-metal/tt-project/t2089")
IN = Path("/home/smarton/fasth3/data/t2089/in")
FX = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture")
REASON = ("the arms need task 2086's kit, the Flash weights, the voice file and the clips of blx04 jobs 432, 491 and "
          "497 for the frame checks, all on blx04; none of them may be copied to a borrowed box.")
CLIPS = "J:42,K:42,W1:42,W2:42,W3:42,JW:42,W1:43,W1:44,W2:43,W2:44,W3:43,W3:44,JW:43,JW:44"


def sub(text, old, new, n=1):
    assert text.count(old) == n, (old[:60], text.count(old))
    return text.replace(old, new)


def ren(text):
    return text.replace("2086", "2089").replace("flash-scene", "flash-word")


# The wordings. K is task 1785's one-speaker prompt; J is job 432's two-speaker prompt. Nothing else changes.
k = (Path("/home/smarton/fasth3/data/t2082/in/prompt-1785.txt")).read_text()
j = (FX / "prompt-served.txt").read_text()
K_OLD = 'says clearly, in a calm voice: "The quick delivery'
J_OLD = 'and says cheerfully: "Welcome to Greenfield!'
WORD = {
    "W1": (k, K_OLD, 'says clearly, in a calm voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "W2": (k, K_OLD, 'says clearly, in an adult man\'s calm low voice: "The quick delivery'),
    "W3": (k, K_OLD, 'says clearly, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "The quick delivery'),
    "JW": (j, J_OLD, 'and says cheerfully, in an adult man\'s calm low voice, speaking with the voice of <Audio 1>: "Welcome to Greenfield!'),
}
for arm, (base, old, new) in WORD.items():
    (IN / f"prompt-{arm}.txt").write_text(sub(base, old, new))
    print(arm, hashlib.sha256((IN / f"prompt-{arm}.txt").read_bytes()).hexdigest()[:12], repr(new))

d = ren((K / "drive2086.py").read_text())
d = sub(d, '"/home/smarton/fasth3/data/t2082/in"', '"/home/smarton/fasth3/data/t2082/in"')  # task 1785's inputs stay
a0 = d.index("MAN = Path(os.environ.get(")
a1 = d.index("}\n", d.index('"PMK":', a0)) + 2
arms = '''WORDS = Path(os.environ.get("T2089_WORDS", "/home/smarton/fasth3/data/t2089/in"))  # the wording arms' prompt files
_FL = ("first", "last", "voice")  # job 432's form: start + last picture and the voice
_K = {**J432, "prompt": K1785["prompt"]}  # job 491's arm P: job 432's pictures and voice, task 1785's prompt
ARMS = {  # job 432's pictures, voice and form in every arm; only the prompt changes
    "J": (J432, "job 432's request unchanged (hedgehog pictures, two-speaker prompt)", _FL),
    "K": (_K, "task 1785's cartoon one-speaker prompt unchanged (job 491's arm P)", _FL),
    "W1": ({**J432, "prompt": WORDS / "prompt-W1.txt"}, "K with the line spoken 'with the voice of <Audio 1>'", _FL),
    "W2": ({**J432, "prompt": WORDS / "prompt-W2.txt"}, "K with the voice described: 'an adult man's calm low voice'", _FL),
    "W3": ({**J432, "prompt": WORDS / "prompt-W3.txt"}, "K with both: the voice described and named as <Audio 1>", _FL),
    "JW": ({**J432, "prompt": WORDS / "prompt-JW.txt"}, "job 432's two-speaker prompt with W3's wording on the hedgehog's line", _FL),
}
'''
d = d[:a0] + arms + d[a1:]
assert "MANS" not in d and "_PL" not in d and "_PICS_MAN" not in d, "a name of the old arm table is still used"
(T / "drive2089.py").write_text(d)

s = ren((K / "job2086.sh").read_text())
s = sub(s, "^(J|M|HM|MK|PM|PHK|PHM|PMK):[0-9]+$", "^(J|K|W1|W2|W3|JW):[0-9]+$")
s = sub(s, "is not arm:seed of J M HM MK PM PHK PHM PMK", "is not arm:seed of J K W1 W2 W3 JW")
s = sub(s, "IN=/home/smarton/fasth3/data/t2082/in; MAN=/home/smarton/fasth3/data/flash-voice-authors/in/voice; FX=",
        "IN=/home/smarton/fasth3/data/t2082/in; WORDS=$Q/in; FX=")
s = sub(s, "$IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/prompt-1785.txt $MAN/first.png $MAN/last.png $MAN/voice.wav $MAN/prompt.txt",
        "$IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/prompt-1785.txt $WORDS/prompt-W1.txt $WORDS/prompt-W2.txt $WORDS/prompt-W3.txt $WORDS/prompt-JW.txt")
s = sub(s, "export T2089_OUT=$O T2089_IN=$IN T2089_MAN=$MAN", "export T2089_OUT=$O T2089_IN=$IN T2089_WORDS=$WORDS")
assert "MAN" not in s, "the man scene is not in this job"
(T / "job2089.sh").write_text(s)

c = ren((K / "chain2086.sh").read_text())
i0 = c.index('export FASTH3_BLX04_REASON="')
i1 = c.index("\n", i0)
c = c[:i0] + f'export FASTH3_BLX04_REASON="{REASON}"' + c[i1:]
(T / "chain2089.sh").write_text(c)
(T / "blx04-submit.sh").write_text(ren((K / "blx04-submit.sh").read_text()))
(T / "env2089.yaml").write_text((K / "env2086.yaml").read_text())
(T / "job-w1.spec").write_text(
    "ID=s-t2089-w1\nTASK=t2089\nCONFIG=s-t2089-w1\nTIMEOUT=600\nWORKDIR=/home/smarton/fasth3/data/t2089\n"
    "ENV=/home/smarton/fasth3/data/t2089/kit/env2089.yaml\n"
    f"CMD=bash /home/smarton/fasth3/data/t2089/kit/job2089.sh w1 570 {CLIPS}\n"
    f"# blx04 reason: {REASON}\n# blx04 due: 20:15\n")
print("ok", len(d), len(s))
