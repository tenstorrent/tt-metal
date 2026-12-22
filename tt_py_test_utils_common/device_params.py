# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from loguru import logger


def get_updated_device_params(device_params):
    import ttnn

    new_device_params = device_params.copy()

    dispatch_core_axis = new_device_params.pop("dispatch_core_axis", None)
    dispatch_core_type = new_device_params.pop("dispatch_core_type", None)
    fabric_tensix_config = new_device_params.get("fabric_tensix_config", None)

    if ttnn.device.is_blackhole():
        # Only when both fabric_config and fabric_tensix_config are set, we can use ROW dispatch, otherwise force to use COL dispatch
        fabric_config = new_device_params.get("fabric_config", None)
        if not (fabric_config and fabric_tensix_config):
            # When not both are set, force COL dispatch
            if dispatch_core_axis == ttnn.DispatchCoreAxis.ROW:
                logger.warning(
                    "ROW dispatch requires both fabric and tensix config, using DispatchCoreAxis.COL instead."
                )
                dispatch_core_axis = ttnn.DispatchCoreAxis.COL
        elif fabric_config and fabric_tensix_config:
            logger.warning(
                f"Blackhole with fabric_config and fabric_tensix_config enabled, using fabric_tensix_config={fabric_tensix_config}"
            )

    dispatch_core_config = ttnn.DispatchCoreConfig(dispatch_core_type, dispatch_core_axis, fabric_tensix_config)
    new_device_params["dispatch_core_config"] = dispatch_core_config

    return new_device_params


FABRIC_PARAMS = ("fabric_config", "reliability_mode", "fabric_tensix_config", "fabric_manager", "fabric_router_config")


# Must be called before creating the mesh device. Does nothing if fabric_config is not set.
def apply_fabric_config(
    fabric_config, reliability_mode=None, fabric_tensix_config=None, fabric_manager=None, fabric_router_config=None
):
    import ttnn

    if not fabric_config:
        return
    args = [
        fabric_config,
        ttnn.FabricReliabilityMode.STRICT_INIT if reliability_mode is None else reliability_mode,
        None,
        # Tensix extensions move some fabric router sender channels onto a tensix (mux) kernel.
        ttnn.FabricTensixConfig.DISABLED if fabric_tensix_config is None else fabric_tensix_config,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT if fabric_manager is None else fabric_manager,
    ]
    if fabric_router_config is not None:
        args.append(fabric_router_config)
    ttnn.set_fabric_config(*args)


# Only after apply_fabric_config set a fabric: setting DISABLED without one might be unstable.
def reset_fabric_config(fabric_config):
    import ttnn

    if fabric_config:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def open_mesh(mesh_shape, device_params):
    """Set the fabric and open a mesh with device_params, as the mesh_device fixture does. Close it with close_mesh."""
    import ttnn

    params = get_updated_device_params(device_params)
    params.pop("require_exact_physical_num_devices", None)
    fabric = {key: params.pop(key, None) for key in FABRIC_PARAMS}
    apply_fabric_config(**fabric)

    # A failed open closes what it opened and resets the fabric, so the next open starts clean.
    try:
        if not isinstance(mesh_shape, ttnn.MeshShape):
            mesh_shape = ttnn.MeshShape(*mesh_shape)
        system_mesh_shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
        # Fabric requires every device in the system to be active, so on all-PCIe systems a smaller fabric mesh is
        # opened as a submesh of the full system mesh. On clusters with remote chips, fast dispatch already opens every
        # chip once a remote chip is requested.
        open_as_submesh = (
            fabric["fabric_config"]
            and not ttnn.using_distributed_env()
            and ttnn.get_num_pcie_devices() == ttnn.get_num_devices()
            and "offset" not in params
            and "physical_device_ids" not in params
            and mesh_shape.mesh_size() < system_mesh_shape.mesh_size()
            and mesh_shape.dims() == system_mesh_shape.dims()
            and all(mesh_shape[i] <= system_mesh_shape[i] for i in range(mesh_shape.dims()))
        )
        if open_as_submesh:
            parent_mesh_device = ttnn.open_mesh_device(mesh_shape=system_mesh_shape, **params)
            try:
                mesh_device = parent_mesh_device.create_submesh(mesh_shape)
            except Exception:
                _cleanup(ttnn.close_mesh_device, parent_mesh_device)
                raise
        else:
            parent_mesh_device = mesh_device = ttnn.open_mesh_device(mesh_shape=mesh_shape, **params)
    except Exception:
        _cleanup(reset_fabric_config, fabric["fabric_config"])
        raise
    mesh_device.opened_parent_mesh_device = parent_mesh_device
    mesh_device.opened_fabric_config = fabric["fabric_config"]
    return mesh_device


def close_mesh(mesh_device):
    """Close a mesh from open_mesh, its submeshes and parent, and disable the fabric it set."""
    import ttnn

    parent_mesh_device, fabric_config = mesh_device.opened_parent_mesh_device, mesh_device.opened_fabric_config
    del mesh_device.opened_parent_mesh_device, mesh_device.opened_fabric_config
    # Every step runs even if an earlier one fails; the first error is raised at the end.
    errors = [_cleanup(ttnn.close_mesh_device, submesh) for submesh in mesh_device.get_submeshes()]
    if parent_mesh_device is not mesh_device:
        errors.append(_cleanup(ttnn.close_mesh_device, mesh_device))
    errors.append(_cleanup(ttnn.close_mesh_device, parent_mesh_device))
    errors.append(_cleanup(reset_fabric_config, fabric_config))
    first_error = next((error for error in errors if error is not None), None)
    if first_error is not None:
        raise first_error


def _cleanup(step, *args):
    try:
        step(*args)
    except Exception as error:
        logger.warning(f"{getattr(step, '__name__', step)} failed during mesh cleanup: {error}")
        return error
    return None
