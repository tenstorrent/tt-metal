# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Program-descriptor configuration for TT-Metal's experimental fabric mux V2 (a forwarder and a manager RISC on one
core; clients use the device-side FabricMuxV2Sender)."""

import ttnn

_fabric_mux_v2 = ttnn._ttnn.operations.experimental.fabric_mux_v2

Config = _fabric_mux_v2.Config
add_to_program = _fabric_mux_v2.add_to_program
client_runtime_args = _fabric_mux_v2.client_runtime_args

__all__ = [
    "Config",
    "add_to_program",
    "client_runtime_args",
]
