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

LEARNING_RATE = 1.0e-5
BETAS = (0.9, 0.999)
EPSILON = 1.0e-8
WEIGHT_DECAY = 0.0
SETTINGS = dict(lr=LEARNING_RATE, betas=BETAS, eps=EPSILON, weight_decay=WEIGHT_DECAY)


def param_groups(state, keys):
    """The checkpoint's optimizer parameter groups, or the ones a start state that holds none would have.

    A run starts from a state with no optimizer at all. Giving it the groups it would have had, rather than
    leaving them missing, keeps a full export from failing at the first save of a run instead of at its start.
    """
    groups = (state.get("optimizer") or {}).get("param_groups")
    if groups is None:
        return [dict(params=list(range(len(keys))), **SETTINGS)]
    if len(groups) != 1:
        raise ValueError(f"Expected one optimizer parameter group, got {len(groups)}")
    if len(groups[0]["params"]) != len(keys) or len(set(groups[0]["params"])) != len(keys):
        raise ValueError(f"Expected {len(keys)} distinct optimizer IDs, got {len(groups[0]['params'])}")
    for name, want in SETTINGS.items():
        got = groups[0].get(name, want)
        got = tuple(got) if isinstance(want, tuple) else float(got)
        if got != want:
            raise ValueError(f"The checkpoint trains with {name}={got}, this trainer with {want}")
    return groups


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
    source = state["optimizer"]["state"]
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
