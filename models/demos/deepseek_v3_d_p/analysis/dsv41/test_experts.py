# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.experts import routed_ns, traffic_skew


def test_busiest_chip() -> None:
    # 256 home rows, 12 experts. 54 tiles at balance and 102 at double load.
    assert routed_ns(256) == pytest.approx(747580)
    assert routed_ns(256, skew=2.0) == pytest.approx(950140)
    assert routed_ns(256, skew=traffic_skew(4, 131072)) == pytest.approx(972421.6)
    assert traffic_skew(8, 1024000) == 2.07


def test_resumed_and_split() -> None:
    # 5120 new rows, same six routes per token. 36 vs 72 tiles after slack.
    assert routed_ns(160) == pytest.approx(671620)
    assert routed_ns(320, 16) == pytest.approx(1191940)
    # Extreme concentration on one chip exceeds the fit's implied gate peak.
    assert routed_ns(256, skew=32) > 8_800_000


@pytest.mark.parametrize("args", [(0,), (128, 8), (128, 16, 17), (128, 32, float("nan")), (128, 32, True)])
def test_invalid_load(args: tuple) -> None:
    with pytest.raises(ValueError):
        routed_ns(*args)
