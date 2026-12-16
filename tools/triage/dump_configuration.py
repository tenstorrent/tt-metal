#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Usage:
    dump_configuration [--scope=<scope>]

Options:
    --scope=<scope>     Filter by scope: environment, rtOptions, ttnnConfig. Shows all if not specified.

Description:
    Dumps configuration data from Inspector: environment variables, runtime options,
    and TTNN configuration. Groups output by scope. TTNN configuration is no longer recorded
    by the runtime; its scope is listed with a single "<removed>" row.

Owner:
    onenezicTT
"""

from dataclasses import dataclass
from typing import Any
from configuration_provider import run as get_configuration
from triage import ScriptConfig, ScriptPriority, triage_field, run_script
from utils import REMOVED_FIELD


script_config = ScriptConfig(
    depends=["configuration_provider"],
    priority=ScriptPriority.HIGH,
)


REMOVED_TTNN_CONFIG_SCOPE = "ttnnConfig"


@dataclass
class ConfigEntry:
    scope: str = triage_field("Scope")
    name: str = triage_field("Name")
    value: str = triage_field("Value")


def run(args, context):
    scope_filter = args["--scope"]

    entries = get_configuration(args, context).all()

    # Group by scope
    by_scope: dict[str, list[Any]] = {}
    for entry in entries:
        scope = entry.scope
        by_scope.setdefault(scope, []).append(entry)

    all_entries = []
    for scope_name, items in sorted(by_scope.items()):
        if scope_filter and scope_name != scope_filter:
            continue
        for item in sorted(items, key=lambda x: x.name):
            all_entries.append(
                ConfigEntry(
                    scope=scope_name,
                    name=item.name,
                    value=item.value,
                )
            )

    # The ttnnConfig scope was removed from Inspector; keep the section so the output layout stays stable.
    if not scope_filter or scope_filter == REMOVED_TTNN_CONFIG_SCOPE:
        all_entries.append(ConfigEntry(scope=REMOVED_TTNN_CONFIG_SCOPE, name=REMOVED_FIELD, value=REMOVED_FIELD))

    return all_entries


if __name__ == "__main__":
    run_script()
