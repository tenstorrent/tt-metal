# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-G1 chip half (K-G, D-715): ``demo/decode_demo.py`` unchanged, with the five taps armed and every verify round's taps dumped to ``$QWEN4_DFL_TAPS_OUT`` (torch file, ``g1_pcc.py`` format).

Run it like the demo (all four chips, same flags): ``python g1_decode_taps.py --ring --mtp --live 16 --users 16 --prefill sp4 --prompts-file ... [--new-tokens 128]``.  It
  * installs ``hc_taps`` BEFORE ``MtpV2Model.__init__`` (the TAPS slots are allocated first, the stage bodies read ``hc_taps.active()`` at trace capture),
  * wraps ``MtpV2Model.round``: after the round returns (verdict read = the stage traces are done) it reads the 5 slots of device 0 back (rows 0 .. 2B - 1) and keeps (x, d, pos, taps);
  * wraps ``MtpV2Model.close``: writes the dump.  Readback adds ~5-10 ms per round: this is a correctness pass, not a timing window.
Env: QWEN4_DFL_TAP_SOURCE=A|B (hidden_source, default A).  Memory: ~0.65 MB per round (a 128-token pass is ~80 rounds).
"""
from __future__ import annotations

import os
import runpy
import signal
import sys
from pathlib import Path

import numpy as np
import torch

OUT = os.environ.get("QWEN4_DFL_TAPS_OUT")


def main() -> None:
    if not OUT:
        raise SystemExit("QWEN4_DFL_TAPS_OUT=<dump.pt> is required")
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

    rounds, meta = [], {}
    init, rnd, close = MtpV2Model.__init__, MtpV2Model.round, MtpV2Model.close

    def init_(self, mesh, *a, **kw):
        t = hc_taps.install(mesh)
        meta["source"] = t.source
        init(self, mesh, *a, **kw)
        meta["B"] = self.B

    def round_(self, x, d, pos, *a, **kw):
        out = rnd(self, x, d, pos, *a, **kw)
        t = hc_taps.active()
        rounds.append(
            dict(
                x=x.clone().long(),
                d=d.clone().long(),
                pos=torch.as_tensor(np.asarray(pos)).long().clone(),
                taps=t.read_host(0)[:, : 2 * self.B].clone(),
            )
        )
        return out

    def save():
        torch.save(dict(B=meta["B"], W=2, source=meta["source"], rounds=rounds), OUT + ".tmp")
        os.replace(OUT + ".tmp", OUT)
        print(f"g1_decode_taps: wrote {OUT}: {len(rounds)} rounds, B={meta['B']}, source {meta['source']}", flush=True)

    def close_(self):
        save()
        close(self)

    def on_term(*_):  # the window's time box is a SIGTERM (never SIGKILL): keep what was captured, then unwind normally
        if rounds:
            save()
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, on_term)
    MtpV2Model.__init__, MtpV2Model.round, MtpV2Model.close = init_, round_, close_
    demo = Path(__file__).resolve().parents[3] / "demo" / "decode_demo.py"
    sys.argv = [str(demo), *sys.argv[1:]]
    runpy.run_path(str(demo), run_name="__main__")


if __name__ == "__main__":
    main()
