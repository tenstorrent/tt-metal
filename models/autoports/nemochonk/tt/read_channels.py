# SPDX-License-Identifier: Apache-2.0
"""Alternative Blackhole response channels for split expert reads in the prompt."""

# Each triple gives the channel for ordinary, slow up and slow down
# streams respectively. Leave the gate-only readers out of the trial.
CHANNELS = {
    "late0": (1, 0, 0),
    "late2": (1, 2, 2),
    "late3": (1, 3, 3),
    "late02": (1, 0, 2),
    "late20": (1, 2, 0),
    "up2": (1, 2, 1),
    "down2": (1, 1, 2),
    **{f"all{i}": (i, i, i) for i in (0, 2, 3)},
}


def channel(mode, k, bank, lane):
    normal, up, down = CHANNELS[mode]
    if k == 24 and (bank, lane) == (3, 2):
        return up
    if k == 32 and lane == 1 and bank in (1, 3, 6):
        return down
    return normal
