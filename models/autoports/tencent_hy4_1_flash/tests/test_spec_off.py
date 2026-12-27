# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""With HY41_SPEC unset or 0 the backend must not import, build, capture or call anything of tt/spec. Host only, no boards: tt/backend.py itself, with stand-ins for ttnn and for everything
that it builds. Control: with HY41_SPEC=3 the same calls do reach tt/spec.

  python tests/test_spec_off.py"""
import os
import sys
from types import SimpleNamespace as N
from unittest.mock import MagicMock

SPEC = "models.autoports.tencent_hy4_1_flash.tt.spec"


def session(value):
    """starts a backend, reads a prompt, 3 steps of one user, 1 of 16, ends -> what of tt/spec was touched"""
    os.environ.pop("HY41_SPEC", None)
    if value is not None:
        os.environ["HY41_SPEC"] = value
    for k in [k for k in sys.modules if k.startswith("models.autoports.tencent_hy4_1_flash.tt") or k == "ttnn" or k.startswith("ttnn.")]:
        del sys.modules[k]
    sys.modules["ttnn"] = MagicMock()
    from models.autoports.tencent_hy4_1_flash.tt import backend as B
    from models.autoports.tencent_hy4_1_flash.tt.decode16 import users
    from models.autoports.tencent_hy4_1_flash.tt.prefill import prefill

    early = [k for k in sys.modules if k.startswith(SPEC)]
    built = []
    if value == "3":
        from models.autoports.tencent_hy4_1_flash.tt.spec import program

        program.Verify = lambda *a, **k: built.append("Verify") or MagicMock()
    one, pre = MagicMock(), MagicMock()
    one.step.side_effect = range(1, 100)
    one.token.return_value = 7
    pre.take.side_effect = lambda left, at: left
    B.Checkpoint = B.Weights = B.Arena = B.Snapshots = MagicMock()
    B.E = B.ttnn = MagicMock()
    B.OneUser = lambda *a, **k: one
    users.SixteenUsers, prefill.Prefill = MagicMock(), lambda *a, **k: pre
    b = B.DeviceBackend(MagicMock(), "", None, N(slots=16, kv_block=256, max_len=4096, snapshots=2, vocab=8))
    b.allocate(64)
    b.warmup(False), b.warmup(True)
    b.write_pages(0, 0, [1, 2])
    b.prefill(0, [5] * 12, 0, 10, "token", B.GREEDY)
    if value != "3":  # with drafts these steps go to tt/spec, whose device is a stand-in here
        r = lambda n: N(position=[10] + [-1] * (n - 1), slot_index=[0] * n, last3=[[1, 2, 3]] * n, sampling=[B.GREEDY] * n)
        for q in (r(1), None, None, r(16)):
            n = 1 if q is None else len(q.position)
            b.read_end(b.decode(N(reload=q, bucket=n, want="token")))
        b.snapshot_save(0, 256, 1), b.snapshot_load(1, 0, 256), b.release(0)
    out = dict(early=early, modules=[k for k in sys.modules if k.startswith(SPEC)], built=built, spec=b.spec is not None, verify="verify" in vars(b), stats=[k for k in b.stats() if k.startswith("spec")], steps=one.step.call_count)
    if value != "3":
        b.close()
    return out


def main():
    bad = 0
    for v in (None, "0"):
        x = session(v)
        ok = not (x["early"] or x["modules"] or x["built"] or x["spec"] or x["verify"] or x["stats"]) and x["steps"] >= 4
        bad += not ok
        print(f"RES {'ok   ' if ok else 'WRONG'} HY41_SPEC {'unset' if v is None else v}: {x}", flush=True)
    x = session("3")
    ok = bool(x["modules"] and x["built"] and x["spec"] and x["verify"] and x["stats"])
    print(f"RES {'ok   ' if ok else 'WRONG'} control, HY41_SPEC=3 is seen: {x}", flush=True)
    raise SystemExit(bool(bad or not ok))


if __name__ == "__main__":
    main()
