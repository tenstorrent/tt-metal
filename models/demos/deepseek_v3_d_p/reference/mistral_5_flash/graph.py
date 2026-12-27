# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Run each reference block and record the named tensors used by the device tests."""

from typing import NamedTuple


class Step(NamedTuple):
    name: str
    inputs: tuple[str, ...]
    output: str


class Ctx(NamedTuple):
    layer: int
    start: int
    length: int
    state: object


def noop(name, tensor):
    pass


def validate_graph(steps):
    known, names = {"in"}, set()
    for step in steps:
        if step.name in names or step.output in known:
            raise ValueError(f"Duplicate step or output in {step}")
        if missing := set(step.inputs) - known:
            raise ValueError(f"Step {step.name} reads missing boundaries {missing}")
        known.add(step.output)
        names.add(step.name)
    if not steps or steps[-1].output != "out":
        raise ValueError("Expected the final step to write 'out'")


def run_block(steps, component, ctx, h_in, rec=noop, overrides=None, prefix=""):
    """Use overrides to compare stored expert weights under the same inputs and recorder."""
    overrides = overrides or {}
    values = {"in": h_in}
    rec(f"{prefix}in", h_in)
    for step in steps:
        fn = overrides.get(step.name) or component(step.name)
        values[step.output] = fn(ctx, *(values[k] for k in step.inputs))
        rec(f"{prefix}{step.output}", values[step.output])
    return values["out"]
