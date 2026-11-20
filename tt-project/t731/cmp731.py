# t731: #702's compare (tt-project/t702/cmp702.py, unchanged) on the ref2v arms in T702_ROOT (data/t731): PSNR/PCC
# against hifi2, stills at frame 72, mp4s, table. Its speed table knows only the t2v and fl2v tags, so the ref2v
# clips are handed to it under one of those names and the row is renamed.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t702"))
import cmp702  # noqa: E402

_speed = cmp702.speed


def speed(arm):
    gens = {"t2v_" + k[len("ref2v_") :]: v for k, v in arm["gens"].items() if k.startswith("ref2v_")}
    out = _speed({"gens": gens})
    return {"ref2v": out["t2v"]} if "t2v" in out else {}


cmp702.speed = speed
sys.exit(cmp702.main())
