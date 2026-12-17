"""index2011.py: writes INDEX.txt of task 2011's private folder (file, bytes, sha256, what it shows).

usage: fasth3-cpu python_env/bin/python tt-project/t2011/index2011.py [<head text file>]
The head text (the result lines of the test) is put above the list when given.
"""
import hashlib
import re
import sys
from pathlib import Path

P = Path("/home/smarton/fasth3/private/flash-sparse-schedule")
WHAT = [
    (r"^side-D-vs-(\w+)-s(\d+)\.mp4$", "pair clip, dense D left, arm {0} right, seed {1}, labelled, 1280 px wide, the arm's sound"),
    (r"^still-D-vs-(\w+)-s(\d+)-f(\d+)\.png$", "still pair, dense D left, arm {0} right, seed {1}, frame {2}"),
    (r"^rows-(\w+)-s(\d+)\.json$", "picture and sound rows of arm {0} against dense, seed {1} (F per region and window, lamps, luma, PSNR, PCC)"),
    (r"^sheet-D-s(\d+)\.png$", "contact sheet of the dense clip, seed {0} (the masks were drawn from it)"),
    (r"^grid-D-s(\d+)-f(\d+)\.png$", "dense frame {1} with a pixel grid, seed {0} (working picture for the boxes)"),
    (r"^boxes-s(\d+)\.json$", "region boxes of seed {0}, drawn from the dense clip only"),
    (r"^masks-s(\d+)\.json$", "frozen masks of seed {0}: areas, dense F, thresholds, time of the freeze"),
    (r"^masks-s(\d+)\.npz$", "frozen masks of seed {0} as arrays"),
    (r"^masks-s(\d+)-overlay\.png$", "the frozen masks over a dense frame, seed {0}"),
    (r"^encodes/(\w+)-s(\d+)\.mp4$", "the encode of arm {0}, seed {1} (libx264 crf 17, aac 192k), made from the lossless frames; VBench read this file"),
    (r"^blind/(\w+)-(A|B)\.png$", "blind pair {0}, side {1} (frames 0, 23, 60, 120, 180, 242)"),
    (r"^blind/(\w+)-motion\.png$", "blind pair {0}: motion maps of both sides"),
    (r"^blind/key/(\w+)\.json$", "key of blind pair {0} (which side is the arm)"),
    (r"^blind/judgement-s(\d+)\.txt$", "the blind look of seed {0}, written before the keys were opened"),
    (r"^tables-s(\d+)\.txt$", "per arm, seed {0}: the 6 x 49 dispatch table, sigmas, mask shares and seconds"),
    (r"^vbench\.txt$", "VBench rows per arm and seed, on the encodes"),
    (r"^sound\.txt$", "speech, voice likeness and loudness rows per arm and seed"),
]


def main():
    head = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else ""
    lines = []
    for f in sorted(p for p in P.rglob("*") if p.is_file() and p.name != "INDEX.txt"):
        rel = str(f.relative_to(P))
        what = "?"
        for pat, text in WHAT:
            m = re.match(pat, rel)
            if m:
                what = text.format(*m.groups())
                break
        lines.append(f"{rel}\t{f.stat().st_size}\t{hashlib.sha256(f.read_bytes()).hexdigest()}\t{what}")
    (P / "INDEX.txt").write_text(head + "\nfile\tbytes\tsha256\twhat it shows\n" + "\n".join(lines) + "\n")
    print(f"INDEX.txt: {len(lines)} files, {sum(1 for x in lines if x.endswith('?'))} with no description")


if __name__ == "__main__":
    main()
