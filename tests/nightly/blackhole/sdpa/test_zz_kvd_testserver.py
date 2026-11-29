# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SCRATCH: persistent runner for test_sparse_kv_dispatch.py's correctness cases. The mesh opens once (fabric from
KVD_FABRIC); requests name cases, which run in-process against the hot-reloaded test module (kernel edits recompile:
the program cache is cleared per request).

KVD_TS_DIR=<dir>: requests req_<id>.json {"cases": [[test_name, {param: value}], ...], "profile": bool, "stop": bool};
result res_<id>.txt: per case PASS / FAIL (first lines of the error) and seconds. A device timeout (hang) stops the
server: the runner resets the board."""
import cProfile
import glob
import importlib
import io
import json
import os
import pstats
import time
import traceback

import pytest

import ttnn
from tests.nightly.blackhole.sdpa import test_sparse_kv_dispatch as kvd

_FABRIC = os.environ.get("KVD_FABRIC", "torus_xy")


@pytest.mark.skipif(not os.environ.get("KVD_TS_DIR"), reason="test server: set KVD_TS_DIR")
@pytest.mark.timeout(0)
@pytest.mark.parametrize("device_params", [kvd._fabric_params(_FABRIC)], indirect=True)
@pytest.mark.parametrize("mesh_device", [kvd._MESH], indirect=True)
def test_zz_kvd_testserver(mesh_device):
    q = os.environ["KVD_TS_DIR"]
    open(f"{q}/ready", "w").write(f"ready {_FABRIC}\n")
    while True:
        reqs = sorted(glob.glob(f"{q}/req_*.json"), key=os.path.getmtime)
        if not reqs:
            time.sleep(0.2)
            continue
        path = reqs[0]
        rid = os.path.basename(path)[4:-5]
        try:
            req = json.load(open(path))
        except json.JSONDecodeError:
            time.sleep(0.3)
            continue
        os.rename(path, f"{q}/run_{rid}.json")
        if req.get("stop"):
            open(f"{q}/res_{rid}.txt", "w").write("stopped\n")
            return
        saved = {k: os.environ.get(k) for k in req.get("env", {})}
        os.environ.update({k: str(v) for k, v in req.get("env", {}).items()})
        mod = importlib.reload(kvd)
        mesh_device.disable_and_clear_program_cache()
        mesh_device.enable_program_cache()
        out, t_all, hung = [], time.time(), False
        cases = req.get("cases", []) + (mod.tier_cases(req["tier"], _FABRIC) if req.get("tier") else [])
        for name, params in cases:
            fn = getattr(mod, name)
            t0 = time.time()
            pr = cProfile.Profile() if req.get("profile") else None
            try:
                if pr:
                    pr.enable()
                fn(mesh_device, _FABRIC, **params) if name != "test_dispatch_ablate" else fn(mesh_device)
                status = "PASS"
            except pytest.skip.Exception as e:
                status = f"SKIP {e}"
            except Exception as e:
                msg = " | ".join(l for l in traceback.format_exc().splitlines() if "---" not in l)[-600:]
                status = f"FAIL {msg}"
                hung = "TIMEOUT" in str(e) or "Timeout" in str(e)
            finally:
                if pr:
                    pr.disable()
            out.append(f"{status[:4]} {time.time() - t0:6.1f} s  {name} {params}" + (f"\n    {status}" if status != "PASS" else ""))
            if pr:
                s = io.StringIO()
                pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(25)
                out += ["    " + l for l in s.getvalue().splitlines() if l.strip()][:45]
            with open(f"{q}/partial.txt", "w") as f:
                f.write("\n".join(out) + "\n")
            if hung:
                break
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        out.append(f"({time.time() - t_all:.1f} s)")
        with open(f"{q}/res_{rid}.tmp", "w") as f:
            f.write("\n".join(out) + "\n")
        os.rename(f"{q}/res_{rid}.tmp", f"{q}/res_{rid}.txt")
        if hung:
            raise RuntimeError("a case hung: stop the server (the runner resets the board)")
