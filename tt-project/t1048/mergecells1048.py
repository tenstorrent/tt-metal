"""t1048: rebuild cells.json (cells1048.py) and merge the exact-split cells of split.json into it.
  python -I mergecells1048.py   (prints the cell names)"""
import json
from pathlib import Path

import cells1048

HERE = Path(__file__).resolve().parent
SPLIT = cells1048.DEST / "exact-split" / "split.json"


def main():
    c = cells1048.main()
    if SPLIT.exists():
        for k, v in json.loads(SPLIT.read_text())["cells"].items():
            v = dict(v)
            v.setdefault("export", cells1048.EXPORT)
            v.setdefault("file", "Mystic 0.25" if k == "split-subset-mystic" else "10Eros-Max v1.0 Turbo")
            v.setdefault("forwards", 8)
            c[k] = v
    p = HERE / "cells.json"
    tmp = p.with_name(".cells.json.tmp")
    tmp.write_text(json.dumps(c, indent=1) + "\n")
    tmp.rename(p)
    print(sorted(c), len(c))


if __name__ == "__main__":
    main()
