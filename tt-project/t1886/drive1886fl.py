# t1886 device driver of cell fl: the hedgehog first + last + voice case on HyperFlow H3 Flash, seeds 42, 43 and 44 in
# one process. It is tt-project/t1870/drive1870.py without its forward dump and its second decode: the staged
# tt-project/t1842/drive1842.py is loaded as a module (T1870_BASE: same references, noise rule, 243 frames, 1344x768)
# and run as it is, behind one untimed clip of seed 41 as drive1870 has it. Nothing of the pipeline is wrapped.
# Rows, clips and markers are drive1842's own, under T1809_ROOT: results.jsonl, setup.jsonl,
# s<seed>/{frames.yuv,audio.npy,audio.wav,done}, done | failed | stopped. A seed with s<seed>/done is not run again.
# Env: T1870_BASE (the staged drive1842.py), T1886_SEEDS (42,43,44), and drive1842's own T1809_* keys.
import importlib.util
import os
import signal
import sys

SEEDS = [int(s) for s in os.environ.get("T1886_SEEDS", "42,43,44").split(",")]
if not SEEDS or any(s not in (42, 43, 44) for s in SEEDS) or len(set(SEEDS)) != len(SEEDS):
    raise RuntimeError(f"T1886 refused: seeds {SEEDS}")
WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}  # one pass at full size, dense attention, as t1870
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1886 refused: not this job's env: {_bad}")

_spec = importlib.util.spec_from_file_location("drive1808_base", os.environ["T1870_BASE"])
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
d.SEEDS = SEEDS
d.WARM = d.WARM[:1]  # one untimed clip of seed 41 ahead of the kept clips, as drive1870.py
signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())

import pytest  # noqa: E402


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1886(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())
    d._run(mesh_device)
