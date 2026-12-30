# program_spec invariant tests

Invariants of `program_spec.hpp`: the local invariants of `WorkUnitSpec`, the per-field rules of `ProgramSpec`, and
the structural invariants listed at the top of `ProgramSpec` below.

## Listed invariants

`WorkUnitSpec` and `ProgramSpec` as declared in `program_spec.hpp`, with every field and only its invariants.

```cpp
struct WorkUnitSpec {
    std::string name;

    // Invariant:
    // - Must be non-empty.
    // - Must not have repeated kernel names.
    // - At most one compute kernel.
    // - Summed num_threads:
    //   - Gen1: at most 1 across compute kernels, at most 2 across data-movement kernels.
    //   - Gen2: at most 4 across compute kernels, at most 6 across data-movement kernels.
    // - Gen1: the data-movement kernels use distinct config_1xx->processor values and the same
    //   config_1xx->noc_mode. Those in DM_DEDICATED_NOC mode also use distinct config_1xx->noc values,
    //   unless both set config_1xx->dedicated_noc_sharing to SHARED_DISJOINT_TRAFFIC.
    // - For each DataflowBufferSpec these kernels bind, exactly one of them binds it as PRODUCER and
    //   exactly one binds it as CONSUMER. (The producer and consumer may be the same kernel.)
    // - For each ScratchpadSpec, at most one of these kernels binds it,
    //   unless its advanced_options.allow_instance_multi_binding is enabled. On Gen2,
    //   all kernels sharing a scratchpad on a node must be DM kernels.
    // - These kernels bind at most 32 distinct DataflowBufferSpecs on Wormhole, 64 on Blackhole, or 32 on
    //   Quasar. Subject to additional constraints during build.
    Group<KernelSpecName> kernels;

    // Invariant:
    // - Must be non-empty.
    Nodes target_nodes;
};

struct ProgramSpec {
    // Object invariants (excluding most advanced options):
    //
    // Every name resolves:
    // - Each KernelSpec::DFBBinding::dfb_spec_name names a spec in dataflow_buffers.
    // - Each KernelSpec::SemaphoreBinding::semaphore_spec_name names a spec in semaphores.
    // - Each KernelSpec::ScratchpadBinding::scratchpad_spec_name names a spec in scratchpads.
    // - Each KernelSpec::TensorBinding::tensor_parameter_name names a parameter in tensor_parameters.
    // - Each KernelAdvancedOptions::FabricConnectionBinding::fabric_connections_spec_name names a spec in
    //   ProgramAdvancedOptions::fabric_connections.
    // - Each KernelAdvancedOptions::HostDeviceSocketBinding::host_device_socket_parameter_name names a parameter in
    //   ProgramAdvancedOptions::host_device_socket_parameters.
    // - Each name in WorkUnitSpec::kernels names a spec in kernels.
    // - Each DataflowBufferSpec::borrowed_from, when set, names a parameter in tensor_parameters.
    // - Each DFB or scratchpad advanced_options.allocation_override, when set, names an arena
    //   parameter in ProgramAdvancedOptions::sram_arena_parameters.
    //
    // Every declaration is used:
    // - Each kernel is listed by at least one WorkUnitSpec.
    // - Each dataflow buffer is bound by at least one kernel.
    // - Each scratchpad is bound by at least one kernel.
    // - Each tensor parameter is bound by a kernel, or by a dataflow buffer's borrowed_from.
    // - Each SRAM arena parameter is used by a DFB or scratchpad allocation override.
    // - Each fabric connections spec is bound by at least one kernel.
    // - Each host-device socket parameter is bound by a kernel.
    // - (Semaphores are exempt here)
    //
    // Data-movement core assignment:
    // - Gen2: each data-movement kernel can be given num_threads DM cores, the same cores on every node
    //   it runs on, such that kernels in the same WorkUnitSpec get disjoint cores, kernels on the same
    //   side of a DataflowBufferSpec get the same cores, and DM0 and DM1 are never used.
    //
    // DataflowBufferSpec endpoints (across all kernels that bind a given DataflowBufferSpec):
    // - All PRODUCER bindings share access_pattern, and their kernels share num_threads and kind
    //   (compute or data movement). The same holds for all CONSUMER bindings.
    // - Gen1: all data-movement PRODUCER kernels share config_1xx->processor. The same holds for
    //   data-movement CONSUMER kernels.
    // - If any kernel binds it as both PRODUCER and CONSUMER, its PRODUCER kernels and its CONSUMER
    //   kernels are the same set of kernels.
    // - Gen2: on each side, the data-movement kernels agree on whether implicit sync is disabled for it
    //   (via disable_dfb_implicit_sync_for or disable_dfb_implicit_sync_for_all).
    // - Gen2: on each side, the compute kernels agree on what DFBs the SFPU pipeline handles
    // (via sfpu_pipeline_consumed_dfbs or sfpu_pipeline_produced_dfbs), never relay DFBs.
    // - With P the PRODUCER kernels' num_threads and C the CONSUMER kernels' num_threads:
    //   - STRIDED consumers: num_entries % max(P, C) == 0 and num_entries / max(P, C) <= 65535.
    //   - ALL consumers: num_entries % P == 0 and num_entries / P <= 65535.
    //
    // Semaphores:
    // - A SemaphoreSpec bound by a compute kernel is not also bound by a data-movement kernel.
    // - At most one SemaphoreSpec is bound by compute kernels.
    //
    // Fabric connections (for each FabricConnectionsSpec in ProgramAdvancedOptions::fabric_connections):
    // - On each node, at most one kernel binds it.
    // - Each node of a kernel that binds it is in its links, and each node in its links runs a kernel that binds it.
    // - Each node in its links has two free semaphores for each of its targets.
    // - On each device, each (direction, link) is used by at most one connection of the Program, unless
    //   ProgramAdvancedOptions::fabric_connection_options.disable_exclusive_fabric_link_check is set.
    // - The fabric tensix config is not UDM.
    //
    // Host-device sockets (for each parameter in ProgramAdvancedOptions::host_device_socket_parameters):
    // - Exactly one kernel binds it, on one node.
    // - The Program runs on one device.
    //
    // All subobjects uphold their own invariants.

    std::string name;

    // Invariant:
    // - Must not have repeated KernelSpec::unique_id.
    // - Must not be empty.
    Group<KernelSpec> kernels;

    // Invariant:
    // - Must not have repeated DataflowBufferSpec::unique_id.
    Group<DataflowBufferSpec> dataflow_buffers;

    // Invariant:
    // - Must not have repeated SemaphoreSpec::unique_id.
    // - Each node must have at most 16 SemaphoreSpecs associated with them.
    Group<SemaphoreSpec> semaphores;

    // Invariant:
    // - Must not have repeated ScratchpadSpec::unique_id.
    Group<ScratchpadSpec> scratchpads;

    // Invariant:
    // - Must not have repeated TensorParameter::unique_id.
    Group<TensorParameter> tensor_parameters;

    // Invariant:
    // - Must have at least one WorkUnitSpec.
    // - All work_units must be on distinct nodes.
    Group<WorkUnitSpec> work_units;

    ProgramAdvancedOptions advanced_options;
};
```

## Known gaps

- `WorkUnitSpecWithNoKernelsFails` and `EmptyWorkUnitSpecsFails` fail earlier, on "Kernel ... is not referenced by
any WorkUnitSpec", so the checks their names describe are never reached.
- `DMKernelsDifferentNocModesOnDistinctNodesSucceeds` sets both kernels to `DM_DEDICATED_NOC`, so it does not test
what its name says.
- `SemaphoreSharedByComputeAndDMIsRejected` and `ComputeBoundSemaphoreWithNonzeroInitialValueIsRejected` use
`EXPECT_ANY_THROW` and do not pin the error message.
- Untested: a kernel repeated within one `WorkUnitSpec::kernels`; an empty `WorkUnitSpec::target_nodes`; more than
16 SemaphoreSpecs on one node; the Gen1 per-WorkUnitSpec thread budgets; the STRIDED / ALL `num_entries` rules; a
repeated `FabricConnectionsSpec::unique_id`.
