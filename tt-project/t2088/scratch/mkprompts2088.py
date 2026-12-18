"""Task 2088: three prompt arms that each change one thing in arm Q4's prompt (task 2087: prompt-1785-two.txt, mostly
keeps the reference voice) toward arm Q3's (prompt-432-calm.txt, loses it). The pictures and the voice stay job 432's.
R1 scene text, R2 spoken word count, R3 speaker order; R1m = R1 with Q4's closing sentence kept (the 'no music' cue)."""
import re
from pathlib import Path

IN = Path("/home/smarton/fasth3/data/t2082/in")
q4 = (IN / "prompt-1785-two.txt").read_text()
q3 = (IN / "prompt-432-calm.txt").read_text()


def cut(text, a, b=None):  # the part of text from marker a up to marker b (each must occur once)
    assert text.count(a) == 1 and (b is None or text.count(b) == 1), (a, b)
    i = text.index(a)
    return text[i : text.index(b) if b else len(text)]


def sub(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def words(line):
    return len(re.findall(r"[A-Za-z']+", line))


# Q4 = opening scene sentences + two speech sentences + closing sentence; Q3 = the same three parts of job 432's prompt
q4_open = q4[: q4.index("The rabbit stands up")]
q4_talk = cut(q4, "The rabbit stands up", "The shop sign")
q4_close = cut(q4, "The shop sign")
q3_open = q3[: q3.index("The hedgehog gestures warmly")]
q3_close = cut(q3, "The scene features")
assert q4 == q4_open + q4_talk + q4_close and q3_open.endswith(" ") and q4_talk.endswith(" ")

L1, L2 = "The quick delivery arrives on Tuesday morning before the market opens.", "Then we open the shop early on Tuesday."
L1_LONG = "The quick delivery arrives on Tuesday morning before the market opens in town."
L2_LONG = "Then we open the shop early on Tuesday morning too."
H432, R432 = "Welcome to Greenfield! We have the best new garden tools!", "Hold on... Does this dirt make carrots grow instantly? Asking for a friend."
assert H432 in q3 and R432 in q3
# each character's line gets that character's word count in job 432: rabbit 11 -> 13, hedgehog 8 -> 10
assert (words(L1), words(L2), words(L1_LONG), words(L2_LONG), words(R432), words(H432)) == (11, 8, 13, 10, 13, 10)

RAB, HED = "The rabbit stands up, spreads its arms and", "The hedgehog opens its eyes, turns toward the rabbit and"
out = {
    # R1: job 432's scene description (five opening sentences and the closing lighting sentence) around Q4's speech part
    "prompt-split-scene.txt": q3_open + q4_talk + q3_close,
    # R1m: the same with Q4's closing sentence kept as well (it holds the cue 'there is no music')
    "prompt-split-scene-nomusic.txt": q3_open + q4_talk + q4_close.rstrip() + " " + q3_close,
    # R2: both lines longer, scene text and order as in Q4
    "prompt-split-words.txt": sub(sub(q4, L1, L1_LONG), L2, L2_LONG),
    # R3: the two characters change places; the lines and the verbs 'says' / 'answers' stay in position
    "prompt-split-order.txt": sub(sub(sub(q4, RAB + " says", "\0 says"), HED + " answers", RAB + " answers"), "\0 says", HED + " says"),
}
for name, text in out.items():
    assert "\0" not in text and text.count('"') == 4
    (IN / name).write_text(text)
    print(f"== {name} ({len(text)} chars)\n{text}\n")
