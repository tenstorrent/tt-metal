"""Task 2088: task 2073's reader (read2073.py, unchanged) with its table of spoken lines set per arm, so the seconds,
likeness and pitch of each line are read for prompts whose lines are not job 432's. Runs on yyz2-c31u02 beside the reader.
Usage (the reader's own): lines2088.py <reader root> <voice.wav> <rows out.jsonl> <label>=<flac> ...
A label is hf8-swap-<arm>-s<seed>; the names say which character the prompt gives the line to, in spoken order."""
import sys

sys.path.insert(0, sys.argv[1] + "/t2073")
import read2073 as rd  # noqa: E402

L = "The quick delivery arrives on Tuesday morning before the market opens."
Q = "Then we open the shop early on Tuesday."
TABLE = {
    "Q4": [("rabbit", L), ("hedgehog", Q)],
    "R1": [("rabbit", L), ("hedgehog", Q)],
    "R1m": [("rabbit", L), ("hedgehog", Q)],
    "R2": [("rabbit", L[:-1] + " in town."), ("hedgehog", Q[:-1] + " morning too.")],
    "R3": [("hedgehog", L), ("rabbit", Q)],
}
_read = rd.read


def read(asr, spk, ref, label, path, second=None):
    rd.LINES = TABLE[label.split("-")[2]]
    row = _read(asr, spk, ref, label, path, second)
    row["lines_in_spoken_order"] = [n for n, _ in rd.LINES]
    return row


rd.read = read
rd.main()
