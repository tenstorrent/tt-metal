# SPDX-License-Identifier: Apache-2.0
"""Per-window K/V options for the 16-slot, 4096-token prompt trace."""

FEATURES = ("pipe-kv", "row-exp", "dense-pages", "hold-kv", "quick-local")


def parse(value):
    parts = value.split(",")
    if not set(parts).issubset(FEATURES) or len(parts) != len(set(parts)):
        raise ValueError("Use a comma-separated subset of " + ", ".join(FEATURES))
    if "quick-local" in parts and "pipe-kv" not in parts:
        raise ValueError("quick-local needs pipe-kv")
    return value


def configure(stage, value):
    for feature in parse(value).split(","):
        name = feature.replace("-", "_")
        if not hasattr(stage, name):
            raise ValueError(f"Missing K/V schedule option {feature}")
        setattr(stage, name, True)
