#!/usr/bin/env python3
"""check1226.py: CPU check of task #1226's copy of the chain driver before any blx04 job. No device, no model:
ttnn and the tree's modules are stubbed. (1) every plan token resolves (case, seed, source clip); (2) the patched
match_tone + level_detail reproduce task #1205's kept start picture of the pick's clip 8 pixel for pixel from its clip
7's client frame; (3) the same pair on the second picture (ex6) reaches its own first picture's tone and the target.
usage: python check1226.py <plan tokens, comma separated>"""
import os, sys, types
from pathlib import Path
import numpy as np
from PIL import Image

R = Path("/home/smarton/fasth3/data/t1226")
Q = Path("/home/smarton/fasth3/data/t1205/out/lxhc")  # task 1205's kept clips, read only
os.environ.update(T1226_ROOT=str(R / "tmp" / "check"), T1226_DEADLINE="0", T1226_LABEL="lxhc",
                  T1226_FRAME=str(R / "frames" / "ex4-first.png"), T1226_END=str(R / "frames" / "ex4-last.png"))
for name in ("ttnn", "models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3", "models.tt_dit.pipelines.minimax_h3.policy",
             "models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo", "models.tt_dit.tests", "models.tt_dit.tests.models",
             "models.tt_dit.tests.models.minimax_h3", "models.tt_dit.tests.models.minimax_h3.common",
             "models.tt_dit.tests.models.minimax_h3.common_av"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["models.tt_dit.pipelines.minimax_h3"].pipeline_minimax_h3 = sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3"]
sys.modules["models.tt_dit.pipelines.minimax_h3"].policy = sys.modules["models.tt_dit.pipelines.minimax_h3.policy"]
sys.modules["models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo"].MiniMaxH3TurboPipeline = object
sys.modules["models.tt_dit.tests.models.minimax_h3.common"].GALAXY_MESHES = [((4, 8), {})]
sys.modules["models.tt_dit.tests.models.minimax_h3.common_av"].weights_dir = lambda *a, **k: None
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import drive_t1226 as d
except Exception as e:  # the driver's module level needs more of the tree than the stubs give
    print(f"CHECK1226 cannot import the driver on stubs: {type(e).__name__}: {e}"); sys.exit(3)

for token in sys.argv[1].split(","):
    c = d.clip_of(token)
    print(f"{token:18s} name {c['name']:22s} case {c['case']} seed {c['seed']} source {c['source']} chain {c['chain']}")

rgb = np.asarray(Image.open(Q / "lxhc-mlev085-k7.client.png").convert("RGB"))
first = d.first_of("ex4")
a, m = d.match_tone(rgb, first)
b, l = d.level_detail(a, 0.85, first=first)
want = np.asarray(Image.open(Q / "lxhc-mlev085-k8.start.png").convert("RGB"))
same = bool(np.array_equal(b, want))
print("ex4 clip 8 start picture from clip 7's client frame:", m, l, "identical to task 1205's kept start.png:", same,
      "max abs diff", int(np.abs(b.astype(int) - want.astype(int)).max()))
a0, m0 = d.match_tone(rgb)  # the default first picture is still T1226_FRAME (ex4)
assert np.array_equal(a0, a)

f6 = np.asarray(Image.open(d.first_of("ex6")).convert("RGB"))
soft = d.soften(f6, 1.5)  # a stand-in fed-back picture: ex6's first picture, softened and dimmed
dim = np.clip(soft.astype(np.float32) * 0.9 + 4, 0, 255).astype(np.uint8)
a6, m6 = d.match_tone(dim, d.first_of("ex6"))
b6, l6 = d.level_detail(a6, 0.85, first=d.first_of("ex6"))
print("ex6 stand-in:", m6, l6)
ok6 = all(abs(x - y) < 1.0 for x, y in zip(m6["to"], m6["after"])) and (l6.get("detail_after", 0) <= 0.86)
print("CHECK1226", "ok" if same and ok6 else "FAILED", f"(ex4 identical {same}, ex6 tone reached and detail at or under target {ok6})")
sys.exit(0 if same and ok6 else 1)
