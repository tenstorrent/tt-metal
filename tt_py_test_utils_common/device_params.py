# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger


def get_updated_device_params(device_params):
    import ttnn

    new_device_params = device_params.copy()

    dispatch_core_axis = new_device_params.pop("dispatch_core_axis", None)
    dispatch_core_type = new_device_params.pop("dispatch_core_type", None)

    # Blackhole supports only COL dispatch
    if ttnn.device.is_blackhole() and dispatch_core_axis == ttnn.DispatchCoreAxis.ROW:
        logger.warning("Blackhole does not support ROW dispatch, using DispatchCoreAxis.COL instead.")
        dispatch_core_axis = ttnn.DispatchCoreAxis.COL

    dispatch_core_config = ttnn.DispatchCoreConfig(dispatch_core_type, dispatch_core_axis)
    new_device_params["dispatch_core_config"] = dispatch_core_config

    return new_device_params
