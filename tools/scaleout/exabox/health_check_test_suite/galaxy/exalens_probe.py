#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Code readback through exalens: code_readback.py over every chip's instruction memory, through NOC0. Reads only.
# Written against the exalens API that tools/triage uses; confirm it on a healthy chip against the installed exalens.

import argparse
import json
import os
import sys

# the sibling programs, also when run or imported through a link
sys.path.append(os.path.dirname(os.path.realpath(__file__)))


def safe(fn):
    try:
        return {"ok": True, "v": fn()}
    except Exception as e:
        return {"ok": False, "err": f"{type(e).__name__}: {str(e)[:300]}"}


def missing_module_warn(e, chips):
    """An exalens init that fails on a missing python module gets one loud WARN (stderr) naming
    the module and the chip(s). Returns the module."""
    if not isinstance(e, ImportError):
        return None
    mod = getattr(e, "name", None) or "ttexalens"
    msg = (
        f"WARN: hang capture: python module '{mod}' is missing in {sys.executable}: no exalens NOC state for {chips} "
        f"(install tt-exalens into this python)"
    )
    print(msg, file=sys.stderr, flush=True)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="JSON result file")
    ap.add_argument("--code", action="store_true", help="instruction-memory readback of every chip (code_readback.py)")
    ap.add_argument("--budget-s", type=float, default=5.0, help="seconds of reads before it stops at a core boundary")
    ap.add_argument("--cursor-file", help="next core is kept here, so budgeted runs rotate over the box")
    ap.add_argument("--scope", choices=["plain", "full", "smoke"], default="plain")
    a = ap.parse_args()
    if not a.code:
        ap.error("--code is required")
    return code_main(a)


def code_main(a):
    """--code: CODE FAIL/WARN/INFO/SUMMARY lines on stdout; rc 0 once the pass ran (FAIL lines carry the verdict), 3 when
    exalens could not start (no FAIL: the caller reports the part as not run)."""
    import code_readback as cr

    try:
        from ttexalens import tt_exalens_lib as lib
        from ttexalens.context import to_noc_id
        from ttexalens.tt_exalens_init import init_ttexalens

        ctx = init_ttexalens(noc_id=to_noc_id(0))
    except Exception as e:
        missing_module_warn(e, "every chip (instruction-memory readback)")
        print(f"CODE ERROR exalens init: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return 3
    bdfs = safe(lambda: {int(k): str(v) for k, v in ctx.cluster_descriptor.get_chip_pci_bdfs().items()})
    bdf_of = dict(bdfs["v"]) if bdfs["ok"] else {}
    devices = sorted(ctx.devices.values(), key=lambda d: int(d.id))
    # a chip the cluster descriptor gives no BDF for: the UMD open line of this probe's own stdout file
    # (run.log: exalens's UMD prints it there), mapped through sysfs; still none: its lines read 'chip<id> tray ?'
    sys_root = os.environ.get("UB0_SYS_ROOT", "/sys")
    if not all(bdf_of.get(int(d.id)) for d in devices):
        try:
            got = cr.bdf_from_stdout(sys_root)
        except OSError:
            got = {}
        for k, v in got.items():
            if not bdf_of.get(int(k)):
                bdf_of[int(k)] = v
    res = cr.run(
        ctx,
        devices,
        bdf_of,
        budget_s=a.budget_s,
        cursor_file=a.cursor_file,
        scope=a.scope,
        read_timeout_s=2.0,
        read_word=lib.read_word_from_device,
        read_block=getattr(lib, "read_from_device", None),
        out=lambda m: print(m, flush=True),
        fw_of=cr.fw_from_sysfs(bdf_of, sys_root),
    )
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
