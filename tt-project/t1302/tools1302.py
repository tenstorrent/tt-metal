#!/usr/bin/env python
"""t1302: task 1253's look, still and move tools on the Mystic 10 s pair, whose one-pass arm has 8 forwards (-f8).

  fasth3-cpu python -I tools1302.py look mystic-10s-1344x768 243 1344 768
  fasth3-cpu python -I tools1302.py still|move mystic-10s-1344x768 1344 768
"""

import sys
from pathlib import Path

name = sys.argv[1]
src = Path(f"/home/smarton/fasth3/tt-metal/tt-project/t1253/{name}1253.py").read_text()
sys.argv = sys.argv[1:]
exec(compile(src.replace("one-pass-f6", "one-pass-f8"), name, "exec"))
