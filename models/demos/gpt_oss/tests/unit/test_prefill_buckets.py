# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of ModelArgs.get_padded_prefill_len (the prefill buckets, DFLASH_PAD_*): every bucket is a multiple
of 64 (routed prefill: S % 64 == 0), at least the prompt, at most the next power of two (128 minimum), for any number
of sub-buckets per octave (DFLASH_PAD_Q, also 3, 5, 6: steps that do not divide the power of two), fresh and resumed;
the served settings (tt-inference-server's spec) keep their buckets."""

import pytest

from models.demos.gpt_oss.tt.model_config import ModelArgs

PAD_VARS = ("DFLASH_PAD_Q", "DFLASH_PAD_Q_BIG", "DFLASH_PAD_MIN", "DFLASH_PAD_MAX", "DFLASH_PAD_SKIP",
            "DFLASH_PAD_RESUMED_MIN", "DFLASH_PAD_RESUMED_STEP_MIN")  # fmt: skip
SERVED = dict(DFLASH_PAD_Q="4", DFLASH_PAD_MIN="4096", DFLASH_PAD_MAX="131072", DFLASH_PAD_SKIP="114688,1536",
              DFLASH_PAD_RESUMED_MIN="1024", DFLASH_PAD_RESUMED_STEP_MIN="256")  # fmt: skip
LENGTHS = sorted({*range(1, 4097, 37), *range(4096, 131073, 211), 17000, 21844, 32000, 32768, 65535, 65537, 131072})


def _pad(n, resumed=False):
    return ModelArgs.get_padded_prefill_len(None, n, resumed=resumed)


def _pow2(n):
    return 128 if n <= 128 else 1 << (n - 1).bit_length()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in PAD_VARS:
        monkeypatch.delenv(k, raising=False)


@pytest.mark.parametrize("q", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("step_min", [None, "100", "256"])
def test_buckets_multiple_of_64(monkeypatch, q, step_min):
    monkeypatch.setenv("DFLASH_PAD_Q", str(q))
    monkeypatch.setenv("DFLASH_PAD_RESUMED_MIN", "1024")
    if step_min is not None:
        monkeypatch.setenv("DFLASH_PAD_RESUMED_STEP_MIN", step_min)
    for resumed in (False, True):
        for n in LENGTHS:
            b = _pad(n, resumed)
            assert b % 64 == 0 and n <= b <= _pow2(n), (q, step_min, resumed, n, b)


def test_pad_q3_17000(monkeypatch):
    """The reviewed case: DFLASH_PAD_Q=3, 17,000 tokens (p 32768): the step 5461 rounds up to 5632, bucket 4 steps
    (22528; 21844 before)."""
    monkeypatch.setenv("DFLASH_PAD_Q", "3")
    assert _pad(17000) == 22528
    assert _pad(32000) == 32768  # (6 steps = 33792: capped at the power of two)


def test_served_buckets_unchanged(monkeypatch):
    """The served settings: steps p / 8 (fresh, at least 2048) and p / 8 (resumed, at least 256) divide p, so the
    rounding and the cap change no bucket."""
    for k, v in SERVED.items():
        monkeypatch.setenv(k, v)
    skip = {114688, 1536}
    for resumed, pmin, smin in ((False, 4096, 2048), (True, 1024, 256)):
        for n in LENGTHS:
            p = _pow2(n)
            want = p
            if pmin < p <= 131072:
                step = max(smin, p // 8)
                want = -(-n // step) * step
                while want in skip and want < p:
                    want += step
            assert _pad(n, resumed) == want, (resumed, n)
