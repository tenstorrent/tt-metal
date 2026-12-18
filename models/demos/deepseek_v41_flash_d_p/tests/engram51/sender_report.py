# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Measure the sender that takes longest per invocation, without comparing chip clock epochs."""
import json
import sys
from pathlib import Path

import numpy as np


def summarize(path: Path) -> dict:
    log = path.read_text()
    assert "SAFE_PYTEST_RESULT: PASS" in log and "wrapper_rc=0" in log and "1 passed" in log
    raw = [
        json.JSONDecoder().raw_decode(line.split("ENGRAM51 ", 1)[1])[0]["metrics"]
        for line in log.splitlines()
        if 'ENGRAM51 {"kind": "senders"' in line
    ]
    a = np.asarray(raw)
    assert a.shape == (6, 32, 8, 16)
    assert np.all(a[:, :, :, 7].sum((1, 2)) == 5120 * 48)
    a = a.reshape(6, 256, 16)
    slow = a[np.arange(6), a[:, :, 0].argmax(axis=1)]
    out = {"revision": log.splitlines()[0], "slowest": []}
    for r in slow:
        us = r[:7] / 1350
        assert us[0] >= us[1:].sum()
        out["slowest"].append(
            dict(
                chip=int(r[11]),
                sender=int(r[12]),
                rows=int(r[7]),
                packets=int(r[8]),
                peers=int(r[9]),
                **dict(
                    zip(
                        (
                            "total_us",
                            "setup_us",
                            "issue_us",
                            "read_wait_us",
                            "packet_us",
                            "credit_us",
                            "header_flush_us",
                        ),
                        us.round(3).tolist(),
                    )
                ),
                other_us=round(float(us[0] - us[1:].sum()), 3),
            )
        )
    out["mean_us"] = {
        k: round(float(np.mean([s[k] for s in out["slowest"]])), 3) for k in out["slowest"][0] if k.endswith("_us")
    }
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
