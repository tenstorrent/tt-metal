#!/usr/bin/env python3
"""armenv1519.py <drive_t1519p.py> <plan,plan,...>: on CPU, with no device and no ttnn import (task 1487's loader,
armenv1487.py, with the name 1519), the request env the driver builds for every clip of this task's plans under
label v1tp. Checks, per seed of the plans:
  - arm po's env is arm 2p's plus MINIMAX_H3_CHROMA_PICTURE_REF=0 and nothing else, and the key is unset in 2p's;
  - the two clip records are equal but for the names (same seed, case, start picture, length, forwards);
  - po is in none of the per-arm groups (it is not the bicubic arm 2q of task 1487's job 055); the key is in
    REQUEST_KEYS, so it is popped before and after every clip.
Prints the env of each arm and the clip names."""
import ast
import os
import re
import sys
import types
from pathlib import Path

K, A = "MINIMAX_H3_CHROMA_PICTURE_REF", "po"
GROUPS = ("SMALL", "UPSCALE", "USHOT", "SCALE_OF", "DENOISE_OF", "COLOR_OF", "HOLD", "HOLD_FULL", "HOLD_SMALL",
          "INJECT", "PUTBACK", "STEPS_OF", "MATCH", "TRIM_OF", "POST")  # fmt: skip


def load(path, label):
    os.environ.update(T1519_ROOT="/nonexistent", T1519_DEADLINE="0", T1519_LABEL=label, T1519_FRAMES="/frames")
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
    test = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_t1519")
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


def main(driver, plans):
    ns, env_of = load(driver, "v1tp")
    assert ns["ARMS"][A] == ns["ARMS"]["2p"] == "lcm" and A in ns["TWO"] and ns["FAMILY"][A] == ns["FAMILY"]["2p"]
    assert K in ns["REQUEST_KEYS"]
    for group in GROUPS:
        assert group not in ns or (A not in ns[group] and "2p" not in ns[group]), group
    tokens = [t for t in plans.split(",") if t]
    arms, seeds, names = set(), set(), []
    for t in tokens:
        env, c = env_of(t)
        assert c["arm"] in ("2p", A) and t.startswith("ex2s-10-f8-"), t
        assert (env.get(K) == "0") == (c["arm"] == A) and (K in env) == (c["arm"] == A), (t, env)
        arms.add(c["arm"]); seeds.add(c["seed"]); names.append(c["name"])  # noqa: E702
    assert len(set(names)) == len(names), "a clip name twice"
    for seed in sorted(seeds):
        on, c_on = env_of(f"ex2s-10-f8-2p-s{seed}")
        off, c_off = env_of(f"ex2s-10-f8-{A}-s{seed}")
        assert K not in on and off == {**on, K: "0"}, (on, off)
        same = {k for k in c_on if k not in ("name", "token", "arm", "base")}
        assert {k: c_on[k] for k in same} == {k: c_off[k] for k in same}
        assert c_off["name"] == c_on["name"].replace("-2p-", f"-{A}-")
        for arm in ("2p", A):
            assert f"ex2s-10-f8-{arm}-s{seed}" in [re.sub(r"-w2?$", "", t) for t in tokens], (arm, seed)
    on, c_on = env_of("ex2s-10-f8-2p-s44")
    print("2p", on)
    print(f"{A} adds", {k: v for k, v in env_of(f"ex2s-10-f8-{A}-s44")[0].items() if on.get(k) != v})
    print("clip record (2p, seed 44):", {k: v for k, v in c_on.items() if k not in ("prompt",)})
    print("names:", " ".join(names))
    print(f"ARMENV1519 ok: {len(tokens)} clips, seeds {sorted(seeds)}; arm {A} = arm 2p + {K}=0, same seed and picture")


if __name__ == "__main__":
    main(*sys.argv[1:3])
