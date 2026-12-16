# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""DSV4.1 analytical cluster estimates at GLM-5.3 probe chunks (see probes.md)."""

import json
from collections.abc import Iterator

from models.demos.deepseek_v3_d_p.analysis.dsv41.scaling import scaling


def positions() -> Iterator[dict]:
    """Match run_multirank_pcc.sh and summarize_ci_run.py at 7f054772a44."""
    for tokens in (5120, 2560):
        n = 1044480 // tokens
        for d in (0, 50000 // tokens, 100000 // tokens, 256000 // tokens, n // 2 - 1, n - 1):
            end = (d + 1) * tokens
            yield dict(tokens=tokens, chunk_index=d, prefix=d * tokens, end=end, label=f"@{round(end / 1024)}k")


def comparison() -> Iterator[dict]:
    """One chunk per forward, two independent slots, one Galaxy."""
    for probe in positions():
        for row in scaling(probe["tokens"], probe["prefix"]):
            cluster = row["cluster"]
            yield dict(
                probe,
                **{k: row[k] for k in ("cut", "tp", "sp", "ep", "unsupported", "skew", "handoff_ms")},
                cluster=cluster,
                service_ms=sum(cluster["stage_ms"]),
                analytical_tok_s=1000 * probe["tokens"] / cluster["interval_ms"],
            )


if __name__ == "__main__":
    for result in comparison():
        print(json.dumps(result, allow_nan=False))
