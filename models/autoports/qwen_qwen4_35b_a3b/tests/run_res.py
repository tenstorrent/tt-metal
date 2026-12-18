# SPDX-License-Identifier: Apache-2.0
"""Run another test script (default tests/time_decoder.py) with the resident HC blob linked in the decoder.

Qwen4Decoder links the blob itself since 34ab8826a8d (self.res_links); for older decoders this wrapper calls
gdn_layer.link_decoder at the end of Qwen4Decoder.__init__ (before any trace capture). Prints the links per trace. DUMP=path saves the final hyper state and the tokens, taken when
the script calls dec.hyper(), for bit-identity checks between runs
(torch is seeded first, SEED, default 0). ACTIVE=n: after construction only the first n slots are marked active
(dec.active; the mask-aware programs, self.mask_layers, skip the others).
Usage: python tests/run_res.py [script.py]   (the env of the wrapped script applies)."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, MODEL)

import torch  # noqa: E402
from tt.fused import decoder as _dec  # noqa: E402
from tt.fused.gdn_layer import link_decoder  # noqa: E402

_init = _dec.Qwen4Decoder.__init__
_hyper = _dec.Qwen4Decoder.hyper


def _init_res(self, *a, **k):
    _init(self, *a, **k)
    if getattr(self, "res_links", None) is None:  # decoders before 34ab8826a8d do not link themselves
        self.res_links = link_decoder(self)
    print("resident HC blob links per trace:", self.res_links, flush=True)
    if os.environ.get("ACTIVE"):
        from tt.fused.common import write_active

        n = int(os.environ["ACTIVE"])
        write_active(self.active, [1] * n, self.md)
        print(f"ACTIVE: slots 0..{n - 1} active; mask-aware programs {sorted(set(self.mask_layers))}", flush=True)


def _hyper_dump(self):
    h = _hyper(self)
    if os.environ.get("DUMP"):
        torch.save(dict(h=h, tokens=self.read_tokens()), os.environ["DUMP"])
    return h


_dec.Qwen4Decoder.__init__ = _init_res
_dec.Qwen4Decoder.hyper = _hyper_dump

torch.manual_seed(int(os.environ.get("SEED", "0")))  # the wrapped script's unseeded randn: same inputs every run
script = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "time_decoder.py")
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
