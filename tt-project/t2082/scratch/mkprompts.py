"""Task 2082, spare job: prompt variants that split what in job 432's two-speaker prompt loses the reference voice.
Each is one edit of job 432's prompt (Q1-Q3) or of task 1785's prompt (Q4, Q5); the pictures and the voice stay job 432's."""
from pathlib import Path

IN = Path("/home/smarton/fasth3/data/t2082/in")
j = Path("/home/smarton/fasth3/data/flash-fl-voice-packet/fixture/prompt-served.txt").read_text()
k = (IN / "prompt-1785.txt").read_text()


def sub(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


H_SAYS = ', and says cheerfully: "Welcome to Greenfield! We have the best new garden tools!".'
R_SAYS = ', and interrupts to asks in a curious way: "Hold on... Does this dirt make carrots grow instantly? Asking for a friend.".'
out = {
    # one speaker: the hedgehog's line only
    "prompt-432-hedgehog-only.txt": sub(j, R_SAYS, ", and listens without speaking."),
    # one speaker: the rabbit's line only
    "prompt-432-rabbit-only.txt": sub(j, H_SAYS, ", without speaking."),
    # two speakers, task 1785's way of saying it
    "prompt-432-calm.txt": sub(
        sub(j, ", and says cheerfully:", ", and says clearly, in a calm voice:"),
        ", and interrupts to asks in a curious way:",
        ", and says clearly, in a calm voice:",
    ),
    # task 1785's prompt with a second speaker
    "prompt-1785-two.txt": sub(
        k,
        "The hedgehog opens its eyes, turns toward the rabbit and smiles.",
        'The hedgehog opens its eyes, turns toward the rabbit and answers clearly, in a calm voice: "Then we open the shop early on Tuesday."',
    ),
    # task 1785's prompt, job 432's way of saying it
    "prompt-1785-cheerful.txt": sub(k, "says clearly, in a calm voice:", "says cheerfully:"),
}
for name, text in out.items():
    (IN / name).write_text(text)
    print(name, len(text))
