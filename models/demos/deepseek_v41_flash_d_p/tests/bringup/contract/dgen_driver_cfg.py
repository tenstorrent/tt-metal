# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DG.1: tt-d-gen's engine driver (models/demos/common/bringup/testing/dgen_prefill_driver.py, unchanged) with extra
RuntimeConfig fields, for the engine settings the shared driver does not set (tt-d-gen jazpur/dsv4-disag 05e483801:
replay_window, handoff_tail, prefill_token_window; engine/include/engine/runtime/types.hpp:235-243,
bindings/python/src/engine_ext.cpp:303 / 337-338).

    <tt-d-gen python 3.12> dgen_driver_cfg.py <plan.json> <out.json>

plan.json is the shared driver's plan plus
    "driver":  the shared driver's path
    "runtime": {field: value} set on every te.RuntimeConfig the driver makes (before its own fields)
Runs under tt-d-gen's interpreter with only the standard library and tt_engine (never ttnn), as the shared driver.
"""

import json
import runpy
import sys


def main(plan_path: str, out_path: str) -> None:
    plan = json.loads(open(plan_path).read())
    extra = dict(plan.get("runtime") or {})
    import tt_engine as te

    base = te.RuntimeConfig

    def runtime_config():
        cfg = base()
        for k, v in extra.items():
            if not hasattr(cfg, k):
                raise AttributeError(f"tt_engine.RuntimeConfig has no field {k!r} (this tt-d-gen build)")
            setattr(cfg, k, v)
        return cfg

    te.RuntimeConfig = runtime_config  # (the driver does `import tt_engine as te`: the same module object)
    print(f"[dgen driver cfg] RuntimeConfig extra fields {extra}", flush=True)
    sys.argv = [plan["driver"], plan_path, out_path]
    runpy.run_path(plan["driver"], run_name="__main__")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(5)
    main(sys.argv[1], sys.argv[2])
