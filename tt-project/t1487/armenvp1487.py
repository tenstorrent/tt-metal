#!/usr/bin/env python3
"""armenvp1487.py <drive_t1487p.py> <drive_t1487.py>: on CPU, with no device and no ttnn import (armenv1487.py's
loader), the request env the second commit's driver builds per clip. Checks:
  - arm po's env is arm 2p's plus MINIMAX_H3_CHROMA_PICTURE_REF=0, and its clip record is 2p's but for the names
    (labels v1tp and v1tl);
  - po is a new name: in no arm table of the first driver, and in none of the per-arm groups (UPSCALE, USHOT, ...)
    of the second (job 055 used the name 2q, which is the first driver's bicubic arm: its off clips were not arm 2p);
  - every arm of the first driver builds the same env in both drivers, without the key.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from armenv1487 import load  # noqa: E402

K, A = "MINIMAX_H3_CHROMA_PICTURE_REF", "po"
GROUPS = ("SMALL", "UPSCALE", "USHOT", "SCALE_OF", "DENOISE_OF", "COLOR_OF", "HOLD", "HOLD_FULL", "HOLD_SMALL",
          "INJECT", "PUTBACK", "STEPS_OF", "MATCH", "TRIM_OF", "POST")  # fmt: skip


def main(new, old):
    count = 0
    no, env_old = load(old, "v1tl")
    for label in ("v1tp", "v1tl"):
        nn, env_new = load(new, label)
        assert A not in no["ARMS"] and A not in no["TWO"] and K not in no["REQUEST_KEYS"]
        assert nn["ARMS"][A] == nn["ARMS"]["2p"] == "lcm" and A in nn["TWO"]
        assert nn["FAMILY"][A] == nn["FAMILY"]["2p"] == "two"
        assert tuple(k for k in nn["REQUEST_KEYS"] if k != K) == tuple(no["REQUEST_KEYS"]) and K in nn["REQUEST_KEYS"]
        assert {a: v for a, v in nn["ARMS"].items() if a != A} == no["ARMS"]
        assert tuple(a for a in nn["TWO"] if a != A) == tuple(no["TWO"])
        for group in GROUPS:
            if group not in no and group not in nn:
                continue
            assert A not in nn[group] and nn[group] == no[group], group
            assert "2p" not in nn[group], group
        for tail in ("", "-w", "-w2"):
            for cell in ("10-f8", "10-f8r2", "5-f8"):
                if tail and cell.startswith("5"):
                    continue
                on, c_on = env_new(f"ex4s-{cell}-2p-s44{tail}")
                off, c_off = env_new(f"ex4s-{cell}-{A}-s44{tail}")
                assert K not in on and off == {**on, K: "0"}, (on, off)
                same = {k for k in c_on if k not in ("name", "token", "arm", "base")}
                assert {k: c_on[k] for k in same} == {k: c_off[k] for k in same}
                assert c_off["arm"] == A and c_off["name"] == c_on["name"].replace("-2p-", f"-{A}-")
                count += 1
        if label == "v1tl":
            for arm in no["ARMS"]:
                for token in (f"ex4s-10-f8-{arm}-s44", f"ex4fl-10-f3-{arm}-s44", f"ex4s-10-f8-{arm}-s44-w"):
                    got = []
                    for env_of in (env_new, env_old):
                        try:
                            got.append(env_of(token)[0])
                        except AssertionError as e:  # a token the driver refuses: refused alike
                            got.append(f"refused: {e}")
                    assert got[0] == got[1] and K not in got[0], (token, got)
                    count += 1
        else:
            on, off = env_new("ex4s-10-f8-2p-s44")[0], env_new(f"ex4s-10-f8-{A}-s44")[0]
            print("2p", on)
            print(f"{A} adds", {k: v for k, v in off.items() if on.get(k) != v})
            q = env_new("ex4s-10-f8-2q-s44")[0]
            print("2q (job 055's off arm) differs from 2p in", {k: (on.get(k), q.get(k)) for k in set(on) | set(q) if on.get(k) != q.get(k)},
                  "| in UPSCALE:", "2q" in nn["UPSCALE"], "| in USHOT:", "2q" in nn["USHOT"])  # fmt: skip
    print(f"ARMENVP1487 ok: {count} token checks; arm {A} = arm 2p + {K}=0; every other arm unchanged, the key unset")


if __name__ == "__main__":
    main(*sys.argv[1:3])
