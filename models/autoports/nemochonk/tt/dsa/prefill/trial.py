# SPDX-License-Identifier: Apache-2.0
"""Apply DSA prefill experiments to a full prompt or exact window check."""

import argparse
import runpy
import sys

from .stage import DSA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options = (
        "hybrid",
        "hybrid_native",
        "own_queries",
        "canonical",
        "paired",
        "full_stripe",
        "compact",
        "direct",
        "refine",
    )
    for name in options:
        p.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=getattr(DSA, name))
    p.add_argument(
        "check",
        choices=(
            "tt.audit",
            "tt.bench_prompt",
            "tt.dsa.prefill.check_windows",
            "tt.dsa.prefill.check_schedule",
            "tt.dsa.prefill.check_bridge",
            "tt.moe.trial",
            "tt.gdp.precision",
            "tt.teacher",
            "serving.accuracy",
        ),
    )
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.hybrid_native and (a.hybrid or a.canonical):
        p.error("--hybrid-native preserves radix order and excludes --hybrid and --canonical")
    for name in options:
        setattr(DSA, name, getattr(a, name))
    print(a, flush=True)
    sys.argv = [a.check, *a.arguments]
    runpy.run_module("models.autoports.nemochonk." + a.check, run_name="__main__")


if __name__ == "__main__":
    main()
