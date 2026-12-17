# Task 2037: the silence cue after the quoted line, beside the same clip with no cue, from the same start noise,
# in one process (one model load). It runs task 2003's driver (drive2003.py, which runs task 1808's drive1808.py)
# with a second arm `<base>_cue` whose only difference is the prompt.
#   T1808_ARMS=<base>   at (text form, task t2va) or a2 (voice form, task ref2va, references [plain picture, voice])
#   T2003_DIR           the folder that holds drive1808.py and drive2003.py
#   outputs             T1808_ROOT/<base>/s<seed> (the prompt as task 2003 used it) and T1808_ROOT/<base>_cue/s<seed>
# Same noise: drive1808's draw hook is keyed on its global ARM; the cue arm draws as its base arm, and each row's
# `noise` carries the shas (video, audio, cond_anchor, hooked) and `drawn_as`, so the pair of a seed can be checked.
import os
import signal
import sys

import pytest

sys.path.insert(0, os.environ["T2003_DIR"])
import drive2003 as j  # noqa: E402,F401  (its hooks on the sound decode stay on: lat/dec-a-raw.npy with T2003_RAW=1)

d = j.d
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402

CUE = "After saying this he stops talking and stays silent, smiling, until the end."
LINE_END = 'opens."'
SUF = "_cue"

assert len(d.ARMS) == 1 and d.ARMS[0] in ("at", "a2"), d.ARMS
BASE_ARM = d.ARMS[0]
d.ARM_TASK[BASE_ARM + SUF] = d.TASK
d.ARMS = [BASE_ARM, BASE_ARM + SUF]

_inputs0 = d._inputs


def _inputs(arm):
    if not arm.endswith(SUF):
        return _inputs0(arm)
    prompt, call, names, _ = _inputs0(arm[: -len(SUF)])
    assert prompt.count(LINE_END) == 1, prompt
    head, tail = prompt.split(LINE_END)
    cue_prompt = f"{head}{LINE_END} {CUE} {tail.strip()}".strip()
    pfile = d.BASE / "prompt-cue.txt"
    d.BASE.mkdir(parents=True, exist_ok=True)
    pfile.write_text(cue_prompt + "\n")
    (d.BASE / "prompt-plain.txt").write_text(prompt + "\n")
    return cue_prompt, call, names, pfile


d._inputs = _inputs

_draw0 = d.pm.draw_request_latents  # drive1808's hook


def _draw(generator, **kw):
    arm = d.ARM
    if not arm.endswith(SUF):
        return _draw0(generator, **kw)
    d.ARM = arm[: -len(SUF)]
    try:
        out = _draw0(generator, **kw)
    finally:
        d.ARM = arm
    d.NOISE.update(arm=arm, drawn_as=arm[: -len(SUF)])
    return out


d.pm.draw_request_latents = _draw


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t2037(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (d.BASE / "stop").touch())
    d._run(mesh_device)
