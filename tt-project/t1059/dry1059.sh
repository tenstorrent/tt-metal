#!/bin/bash
# t1059 host-only dry run of drive_t1059.py's parts that need no device: the import under the job's environment,
# pytest collection, the start-noise save and the three exports on a short synthetic clip. No device is opened.
#   tt-project/harness/bin/fasth3-cpu bash dry1059.sh
set -eo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1059; D=$(cd "$(dirname "$0")" && pwd)
B=$P/worktrees/t889; W=$R/tree-8f79ff9811f4; T=$R/tmp/dry; rm -rf "${T:?}"; mkdir -p $T/pkg
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$T/pkg:$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export T1059_ROOT=$T/out T1059_CASES=$D/cases.json T1059_LABEL=${1:-hf-default} T1059_DEADLINE=$(($(date +%s) + 500)) T1059_JOB=dry
cp $D/drive_t1059.py $T/pkg/drive_t1059_dry.py
cd $T
python -u - <<'PY'
import os, subprocess, json
from pathlib import Path
import numpy as np, torch
import drive_t1059_dry as d
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
print("label", d.LABEL, "must", d.MUST, "extra", d.EXTRA, "names", [d.name_of(*c) for c in d.MUST + d.EXTRA])
print("arm env", d.ARM_ENV)
d.ROOT.mkdir(parents=True, exist_ok=True)
kw = dict(condition_latent_shapes=(), latent_channels=16, num_latent_frames=5, latent_height=8, latent_width=12,
          num_audio_latents=20, audio_latent_channels=8, patch_size=(1, 2, 2))
out = pm.draw_request_latents(torch.Generator().manual_seed(42), **kw)
print("draw", [None if x is None else tuple(x.shape) for x in out])
print("noise", d._save_noise(42, out, kw))
print(open(d.ROOT / "noise" / f"{d.MODEL}-s42.json").read())
again = pm.draw_request_latents(torch.Generator().manual_seed(42), **kw)
assert torch.equal(again[1], out[1]) and np.array_equal(np.load(d.ROOT / "noise" / f"{d.MODEL}-s42-video.npy"), out[1].float().numpy())
rng = np.random.default_rng(0)
video = rng.integers(0, 255, (25, 768 * 3 // 2, 1344), dtype=np.uint8)
wave = torch.zeros(2, 48000)
for kind, env in (("lossless", {"LTX_EXPORT_LOSSLESS": "1"}), ("crf17", {"LTX_EXPORT_PRESET": "veryfast", "LTX_EXPORT_CRF": "17"}), ("", {})):
    path = d.ROOT / kind / "x.mp4"
    print(kind or "v1", d._export(video, 24, wave, 48000, path, env), "s", path.stat().st_size, "bytes",
          [k for k in os.environ if k.startswith("LTX_EXPORT")])
print(sorted(str(p.relative_to(d.ROOT)) for p in d.ROOT.rglob("*") if p.is_file()))
PY
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1059_dry.py
cp $D/drive_t1059.py $DRV; trap 'rm -f $DRV' EXIT
python -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider --collect-only -q $DRV -k test_t1059 2>&1 | tail -6 || true
for f in $T/out/lossless/x.mp4 $T/out/crf17/x.mp4 $T/out/x.mp4; do
  python -I - "$f" <<'PY'
import sys, av, numpy as np
c = av.open(sys.argv[1]); v = c.streams.video[0]
frames = [f.to_ndarray(format="yuv420p") for f in c.decode(v)]
rng = np.random.default_rng(0); src = rng.integers(0, 255, (25, 768 * 3 // 2, 1344), dtype=np.uint8)
err = float(np.abs(np.stack(frames).astype(int) - src).mean())
print(sys.argv[1].split("/out/")[1], v.codec_context.name, v.codec_context.pix_fmt, v.width, v.height, len(frames), "frames", "mean abs error vs source %.3f" % err, [s.type for s in c.streams])
PY
done
rm -rf "${T:?}"
