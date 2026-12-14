# t1886 device driver of side ab: the seconds row of the voice-encode change, both pad policies in ONE process on the
# tree of 759b1ee379de (HyperFlow H3 Flash, the reference-voice case of cell ref, 6 forwards). The staged
# tt-project/t1842/drive1842.py is loaded as a module (T1870_BASE) and run as it is, except for what PLAN names: per
# clip the class attribute `_reference_audio_pad_to_max_duration` is set (True: the voice zero-padded on the host to the
# longest length, what the tree did before; False: the voice at its own length, this tree's Flash default), and where
# the plan says so that policy's kept voice rows are dropped first, so the clip encodes the voice again.
# Clips: 2 unread ones (one per policy: programs, masks), 4 that encode the voice again (padded, own, padded, own),
# 4 with the kept rows (same order), all of seed 41 with no files; then seed 42 at the tree's default, written as
# s42 and set against the after job's s42 (same tree, same noise: the same bytes are expected).
# Rows are drive1842's own, with `pad_to_max` and `encode_again` added; the `reference encode` log line is kept.
import importlib.util
import os
import re
import signal
import sys

WANT_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}  # one pass at full size, dense attention, as t1870
_bad = {k: os.environ.get(k) for k, v in WANT_ENV.items() if os.environ.get(k) != v}
if _bad:
    raise RuntimeError(f"T1886 refused: not this job's env: {_bad}")

_spec = importlib.util.spec_from_file_location("drive1808_base", os.environ["T1870_BASE"])
d = importlib.util.module_from_spec(_spec)
sys.modules["drive1808_base"] = d
_spec.loader.exec_module(d)  # its own asserts raise here, before the device opens
PLAN = [(True, False), (False, False)] + [(True, True), (False, True)] * 2 + [(True, False), (False, False)] * 2
PLAN += [(False, False)]  # (pad_to_max, encode_again) per clip of the process
d.SEEDS = [42]
d.WARM = [41] * (len(PLAN) - 1)
d.KEEP = re.compile(d.KEEP.pattern + "|reference encode", re.I)
P = d.pf.MiniMaxH3FlashPipeline
assert P._reference_audio_pad_to_max_duration is False, "not a tree with the voice-encode change"
_host0, _call0, _n = d._host, P.__call__, [0]


def _host():  # drive1842 calls it once, right before each clip's pipeline call
    pad, again = PLAN[_n[0]]
    return {**_host0(), "pad_to_max": pad, "encode_again": again, "clip": _n[0]}


def _call(self, *a, **kw):
    pad, again = PLAN[_n[0]]
    _n[0] += 1
    P._reference_audio_pad_to_max_duration = pad
    if again:
        for k in [k for k in self._reference_rows if isinstance(k, tuple) and k[:2] == ("audio", pad)]:
            del self._reference_rows[k]
    return _call0(self, *a, **kw)


d._host = _host
P.__call__ = _call
signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())

import pytest  # noqa: E402


@pytest.mark.parametrize(("mesh_device", "device_params"), d.GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1886ab(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.ROOT / "stop").touch())
    d._run(mesh_device)
