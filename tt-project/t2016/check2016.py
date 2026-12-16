"""Task 2016: no-device check of drive2016.py against the staged tip. It imports the driver, wraps the two policy
functions as the driver does, feeds a stand-in pipeline with the tip's nesting through the traces for both outcomes,
and reads the Mystic file's header digest against the table's key. Prints one CHECK line each; exit 1 on a miss."""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drive2016 as d  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import policy  # noqa: E402

pme, bad = d.pme, []


def check(name, ok, detail=""):
    print(f"CHECK {name}: {'ok' if ok else 'MISS'} {detail}", flush=True)
    ok or bad.append(name)


key = policy.EROS_MAX_V1_TURBO_MYSTIC_025
table = d._table()
check("table has the Mystic row", table is not None and [8, 8, 3, "lcm"] in table.get(key, []), str((table or {}).get(key)))
digest = pme.safetensors_header_digest(Path(os.environ["T2016_V1TM"]))
check("v1tm025 header digest is the table's key", digest == key, digest[:12])
for name in ("refine_sound", "refine_sound_listed"):
    check(f"pipeline module names {name}", hasattr(pme, name))
    d._record_policy(name)
os.environ[d.K + "SAMPLER"] = "lcm"
check("listed, lcm 8 8 3", pme.refine_sound_listed(os.environ, key, (8, 8, 3)) is True)
check("not listed, lcm 8 8 2", pme.refine_sound_listed(os.environ, key, (8, 8, 2)) is False)
check("refine_sound default on", pme.refine_sound(os.environ) is True)
os.environ[d.RS] = "off"
check("refine_sound off", pme.refine_sound(os.environ) is False)
del os.environ[d.RS]
check("policy calls recorded", [p["out"] for p in d.POLICY] == [True, False, True, False], str(d.POLICY[0]))


class Fake:
    """The tip's nesting: the low-res stage and the refine pass each call `_denoise`; the refine pass returns its own
    rows or the rows it was given."""

    def _denoise(self, video, audio):
        return video + 1, audio + 1

    def _denoise_lowres(self, video, audio):
        return self._denoise(video, audio)

    def _denoise_refine(self, video, audio, own_sound=False):
        first, audio = audio, audio.clone()
        video, audio = self._denoise(video, audio)
        return video, audio if own_sound else first

    def _decode_audio(self, audio):
        return audio


for arm, own in (("default", True), ("off", False)):
    fake = Fake()
    for name in ("_denoise_lowres", "_denoise", "_denoise_refine", "_decode_audio"):
        d._trace(fake, name)
    d.LABEL[:] = [f"check-{arm}-"]
    del d.EVENTS[:], d.LOGS[:], d.POLICY[:]
    d.DEPTH[0] = 0
    d.LOGS += [
        "fl2va 1344x768, 243 frames (10.12 s), 72 latent frames, 405 audio latents, 9 steps, anchors=('first', 'last')",
        "low-res first stage: 8 of 8 forwards at latent 32x56",
        "refine pass: 3 forwards from sigma 0.813",
    ]
    if not own:
        os.environ[d.RS] = "off"
    on = pme.refine_sound(os.environ) and pme.refine_sound_listed(os.environ, key, (8, 8, 3))
    v, a = fake._denoise_lowres(torch.zeros(4, 128), torch.zeros(6, 32))
    v, a = fake._denoise_refine(v, a, own_sound=on)
    fake._decode_audio(a)
    line, proof = d._proof(d.FORMS[arm][0], arm, "momo", 42, 11, 1.0)
    os.environ.pop(d.RS, None)
    check(f"arm {arm} proof", proof["as_expected"] and proof["sound_from"] == d.FORMS[arm][4], proof["sound_from"])
sys.exit(1 if bad else 0)
