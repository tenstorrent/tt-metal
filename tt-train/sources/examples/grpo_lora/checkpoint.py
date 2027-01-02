# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""What a checkpoint's optimizer state says, independently of the device: which factor each slot holds.

AdamW numbers its parameters, so a checkpoint's moments are filed under integer IDs while the adapter's
factors are named. Pairing the two by iteration order silently swaps the moments of two factors of the same
shape when a checkpoint is written with its keys in another order, which the Q, K and V factors of a block
invite. A checkpoint this trainer wrote carries the map; one written elsewhere is accepted on export order
alone, and only when its IDs and settings line up with what this trainer trains.
"""

import math

LEARNING_RATE = 1.0e-5
BETAS = (0.9, 0.999)
EPSILON = 1.0e-8
WEIGHT_DECAY = 0.0
SETTINGS = dict(betas=BETAS, eps=EPSILON, weight_decay=WEIGHT_DECAY)


def param_groups(state, keys, learning_rate=None):
    """The checkpoint's optimizer parameter groups, or the ones a start state that holds none would have.

    A run starts from a state with no optimizer at all. Giving it the groups it would have had, rather than
    leaving them missing, keeps a full export from failing at the first save of a run instead of at its start.

    *learning_rate* overrides the checkpoint's own, which may change between restarts: AdamW's moments do not
    depend on it. They do depend on the other settings, so those must match, up to a float32 round trip.
    """
    groups = (state.get("optimizer") or {}).get("param_groups")
    if groups is None:
        return [dict(params=list(range(len(keys))), lr=learning_rate or LEARNING_RATE, **SETTINGS)]
    if len(groups) != 1:
        raise ValueError(f"Expected one optimizer parameter group, got {len(groups)}")
    if len(groups[0]["params"]) != len(keys) or len(set(groups[0]["params"])) != len(keys):
        raise ValueError(f"Expected {len(keys)} distinct optimizer IDs, got {len(groups[0]['params'])}")
    for name, want in SETTINGS.items():
        if name not in groups[0]:
            raise ValueError(f"The checkpoint does not record its optimizer's {name}")
        pair = isinstance(want, tuple)
        got = tuple(map(float, groups[0][name])) if pair else (float(groups[0][name]),)
        if len(got) != (len(want) if pair else 1) or not all(
            math.isclose(g, w, rel_tol=1e-6) for g, w in zip(got, want if pair else (want,))
        ):
            raise ValueError(f"The checkpoint trains with {name}={groups[0][name]}, this trainer with {want}")
    if learning_rate is None:
        if "lr" not in groups[0]:
            raise ValueError("The checkpoint does not record its learning rate: pass one")
        learning_rate = float(groups[0]["lr"])
    return [dict(groups[0], lr=learning_rate, **SETTINGS)]


def factor_names(state, keys, groups):
    """The factor key of every optimizer ID, from the checkpoint's own map or from its export order."""
    names = (state.get("optimizer") or {}).get("param_names")
    ids = groups[0]["params"]
    if names is None:
        return dict(zip(ids, keys, strict=True))
    names = {int(i): str(key) for i, key in names.items()}
    if set(names) != set(ids) or sorted(names.values()) != sorted(keys):
        raise ValueError("The checkpoint's optimizer names do not cover its factors")
    return names


def moments(state, keys):
    """Each factor's AdamW moments, by name, checked against the step the checkpoint was written at."""
    groups = param_groups(state, keys)
    names = factor_names(state, keys, groups)
    source = (state.get("optimizer") or {}).get("state")
    if source is None:
        raise ValueError(f"A state at step {state['step']} without optimizer moments cannot be resumed")
    found = {}
    for i in groups[0]["params"]:
        if i not in source:
            raise ValueError(f"The checkpoint holds no optimizer state for {names[i]}")
        slot = source[i]
        if int(slot["step"].item()) != state["step"]:
            raise ValueError(f"{names[i]} was written at step {slot['step'].item()}, not {state['step']}")
        found[names[i]] = slot
    if set(found) != set(keys):
        raise ValueError("The checkpoint's optimizer state does not cover its factors")
    return found
