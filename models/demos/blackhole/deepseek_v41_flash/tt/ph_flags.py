# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost switches (DSV41_PH_*, default off). ``on(name)`` is the value read at the start of the current P call (``refresh``, called by
pone_driver.prefill_forward): the environment, or, when ``DSV41_PH_LIVE_DIR`` is set, the file ``<dir>/<name>`` (its first character; a
present file wins over the environment), so one server can A/B a switch call by call. ``value(name)`` returns the raw string."""

import os

_NAMES = (
    "DSV41_PH_TL_EV",
    "DSV41_PH_EARLY",
    "DSV41_PH_POSTQ",
    "DSV41_PH_STAGE",
    "DSV41_PH_LOGHASH",
    "DSV41_RFP2_APC_HALO",
    "DSV41_PH_KEYS_BASE_ONLY",
    "DSV41_PH_ONE_KEYS_OFF",
)
_CUR = {}


def _read(name):
    d = os.environ.get("DSV41_PH_LIVE_DIR")
    if d:
        try:
            with open(os.path.join(d, name)) as f:
                v = f.read(64).strip()
                if v:
                    return v
        except OSError:
            pass
    return os.environ.get(name, "0")


def refresh():
    """once per P call: every lane switch's value for this call"""
    for n in _NAMES:
        _CUR[n] = _read(n)


def value(name):
    v = _CUR.get(name)
    return _read(name) if v is None else v


def on(name):
    return value(name) == "1"
