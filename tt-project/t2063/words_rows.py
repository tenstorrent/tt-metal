#!/usr/bin/env python3
"""Task 2063: the words rows of task 2062's single clips as text (task 2047's reader), per recipe and seed.
Rows only, no verdict. usage: words_rows.py [<words-j1.jsonl>]"""
import json
import sys

PATH = "/home/smarton/fasth3/data/t2062/read/words-j1.jsonl"
ARMS = [("srv", "8 + 3 served"), ("fast31a", "fast 3 + 1"), ("e41", "4 + 1"), ("e51", "5 + 1")]
SEEDS = (42, 43, 44)
LINE_WORDS = 10


def main(argv):
    rows = {}
    for line in open(argv[0] if argv else PATH):
        if line.strip():
            row = json.loads(line)
            rows[row["label"]] = row
    print("Words (faster-whisper on CPU): words of the line understood of %d, WER against the line, words heard "
          "outside the line, seconds at speech level / of them unread" % LINE_WORDS)
    for a, name in ARMS:
        cells = []
        for s in SEEDS:
            r = rows.get(f"{a}-s{s}")
            if r is None:
                cells.append(f"s{s} not read")
                continue
            cells.append("s%d %d of %d, WER %.2f, outside %d, %.1f / %.1f s" % (
                s, round(r["words_understood"] * LINE_WORDS), LINE_WORDS, r["wer_line"], r["span_words"],
                r["loud_s"], r["unread_loud_s"]))
        print(f"{name}: " + "; ".join(cells))
    for a, name in ARMS:
        for s in SEEDS:
            r = rows.get(f"{a}-s{s}")
            if r and (r["wer_line"] > 0 or r["span_words"]):
                print(f"heard, {name} s{s}: {r['text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
