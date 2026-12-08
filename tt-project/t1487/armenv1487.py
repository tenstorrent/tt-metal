#!/usr/bin/env python3
"""armenv1487.py <patched driver> <original driver>: on CPU, with no device and no ttnn import, the request env
drive_t1487.py builds per clip, by running the driver's own source: its plain top-level assignments, served_env,
clip_of and the env statements of render() (from `env = ...` up to the size line). Checks, under labels v1tl and v1th:
  - arm 2o's env is arm 2p's plus MINIMAX_H3_CHROMA_RAMP_TRIM=0, and its clip record is 2p's but for the names;
  - every arm of the original driver builds the same env in both drivers, without the key;
  - 2o stands where 2p stands in ARMS, TWO, FAMILY; the key is in REQUEST_KEYS."""
import ast
import os
import re
import sys
import types
from pathlib import Path

K = "MINIMAX_H3_CHROMA_RAMP_TRIM"


def load(path, label):
    os.environ.update(T1487_ROOT="/nonexistent", T1487_DEADLINE="0", T1487_LABEL=label, T1487_FRAMES="/frames")
    tree = ast.parse(open(path).read())
    ns = {"os": os, "re": re, "Path": Path,
          "policy": types.SimpleNamespace(get_num_frames=lambda seconds: {10: 243, 5: 121}[seconds])}  # fmt: skip
    for node in tree.body:
        if isinstance(node, ast.Assign) or (
            isinstance(node, ast.FunctionDef) and node.name in ("served_env", "clip_of")
        ):
            try:
                exec(compile(ast.Module([node], []), path, "exec"), ns)
            except Exception:  # noqa: BLE001  an assignment that needs torch or the device: not part of the env
                pass
    test = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_t1487")
    render = next(n for n in ast.walk(test) if isinstance(n, ast.FunctionDef) and n.name == "render")
    names = [getattr(s.targets[0], "id", None) if isinstance(s, ast.Assign) else None for s in render.body]
    first = names.index("env")
    last = next(i for i, s in enumerate(render.body) if i > first and isinstance(s, ast.Assign)
                and isinstance(s.targets[0], ast.Tuple) and isinstance(s.targets[0].elts[0], ast.Tuple))  # fmt: skip
    code = compile(ast.Module(render.body[first:last], []), path, "exec")

    def env_of(token):
        c = ns["clip_of"](token)
        scope = dict(ns, c=c, forwards=ns["STEPS_OF"].get(c["arm"], c["forwards"]))
        exec(code, scope)
        return scope["env"], c

    return ns, env_of


def main(new, old):
    count = 0
    for label in ("v1tl", "v1th"):
        nn, env_new = load(new, label)
        no, env_old = load(old, label)
        assert "2o" not in no["ARMS"] and K not in no["REQUEST_KEYS"]
        assert nn["ARMS"]["2o"] == nn["ARMS"]["2p"] == "lcm" and "2o" in nn["TWO"]
        assert nn["FAMILY"]["2o"] == nn["FAMILY"]["2p"] == "two"
        assert tuple(k for k in nn["REQUEST_KEYS"] if k != K) == tuple(no["REQUEST_KEYS"]) and K in nn["REQUEST_KEYS"]
        assert {a: v for a, v in nn["ARMS"].items() if a != "2o"} == no["ARMS"]
        assert tuple(a for a in nn["TWO"] if a != "2o") == tuple(no["TWO"])
        for group in ("SMALL", "UPSCALE", "USHOT", "SCALE_OF", "DENOISE_OF", "COLOR_OF", "HOLD", "HOLD_FULL",
                      "HOLD_SMALL", "INJECT", "PUTBACK", "STEPS_OF", "MATCH"):  # fmt: skip
            assert "2o" not in nn[group] and "2p" not in nn[group] and nn[group] == no[group], group
        for tail in ("", "-w", "-w2"):
            for shape, cell in (("s", "10-f8"), ("s", "10-f8r2"), ("s", "5-f8"), ("fl", "10-f3r1")):
                if tail and cell.startswith("5"):
                    continue
                on, c_on = env_new(f"ex4{shape}-{cell}-2p-s44{tail}")
                off, c_off = env_new(f"ex4{shape}-{cell}-2o-s44{tail}")
                assert K not in on and off == {**on, K: "0"}, (on, off)
                same = {k for k in c_on if k not in ("name", "token", "arm", "base")}
                assert {k: c_on[k] for k in same} == {k: c_off[k] for k in same}
                assert c_off["arm"] == "2o" and c_off["name"] == c_on["name"].replace("-2p-", "-2o-")
                count += 1
        for arm in no["ARMS"]:
            for token in (f"ex4s-10-f8-{arm}-s44", f"ex4fl-10-f3-{arm}-s44", f"mos-10-f8r1-{arm}-s42",
                          f"fafl-10-f3r1-{arm}-s44-c1", f"ex4s-10-f8-{arm}-s44-w"):  # fmt: skip
                got = []
                for env_of in (env_new, env_old):
                    try:
                        got.append(env_of(token)[0])
                    except AssertionError as e:  # a token the driver refuses: refused alike
                        got.append(f"refused: {e}")
                assert got[0] == got[1] and K not in got[0], (token, got)
                count += 1
        if label == "v1tl":
            on, off = env_new("ex4s-10-f8-2p-s44")[0], env_new("ex4s-10-f8-2o-s44")[0]
            print("2p", on)
            print("2o adds", {k: v for k, v in off.items() if on.get(k) != v})
            print("2e", env_new("ex4fl-10-f3r1-2e-s44")[0])
    print(f"ARMENV1487 ok: {count} token checks; arm 2o = arm 2p + {K}=0; every other arm unchanged, the key unset")


if __name__ == "__main__":
    main(*sys.argv[1:3])
