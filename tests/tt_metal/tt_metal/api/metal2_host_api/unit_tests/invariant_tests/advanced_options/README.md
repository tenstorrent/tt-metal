# advanced_options invariant tests

Local invariants of the `*AdvancedOptions` structs in `advanced_options.hpp`.  Rules that span several structs (DFB alias
groups, compute-bound semaphore options, PrefetcherPipe roles, lanes and relays, fabric connection binders and links)
are structural and live in `../program_spec/`. The tests of the host-device socket invariants live in
`../kernel_spec/host_device_socket_binding.cpp`.

## Listed invariants

`DFBAdvancedOptions` as declared in `advanced_options.hpp`.
`KernelAdvancedOptions` and `ProgramAdvancedOptions` list only their fabric connection and host-device socket
fields.
Listings for the other advanced options remain to be added.

```cpp
struct DFBAdvancedOptions {
    // Invariant:
    // - Each name refers to another DFB; a DFB cannot alias itself.
    // - Aliased DFBs have instances on identical node sets (from override_placement or the bound
    //   kernels), regardless of how ranges are split.
    Group<DFBSpecName> alias_with;

    // Invariant: May be true only on Gen1 (Wormhole and Blackhole).
    bool allow_instance_multi_binding = false;

    // Invariant: Must not contain duplicate pipe names.
    Group<PrefetcherPipeParamName> prefetcher_pipe_relays;

    // Invariant: When set:
    // - A non-empty subset of the bound kernels' nodes (equality is allowed).
    // - Every node has at least one producer and one consumer bound to this DFB.
    // - Cannot be set together with prefetcher_pipe_relays or DataflowBufferSpec::borrowed_from.
    std::optional<NodeRangeSet> override_placement = std::nullopt;
};

struct KernelAdvancedOptions {
    // (Fields other than the fabric connection and host-device socket bindings are not listed yet.)

    struct FabricConnectionBinding {
        FabricConnectionsSpecName fabric_connections_spec_name;

        // Invariant: A valid C++ identifier.
        std::string accessor_name;
    };
    // Invariant:
    // - fabric_connections_spec_name must be unique across all fabric_connection_bindings.
    // - accessor_name must be unique across all fabric_connection_bindings.
    // - Must be empty if the kernel is a compute kernel.
    // - Gen2: must be empty (not supported yet).
    Group<FabricConnectionBinding> fabric_connection_bindings;

    struct HostDeviceSocketBinding {
        HostDeviceSocketParamName host_device_socket_parameter_name;

        // Invariant: A valid C++ identifier shorter than (or equal to) MAX_ACCESSOR_NAME_LENGTH.
        std::string accessor_name;
    };
    // Invariant:
    // - host_device_socket_parameter_name must be unique across all host_device_socket_bindings.
    // - accessor_name must be unique across all host_device_socket_bindings.
    // - Must be empty if the kernel is a compute kernel.
    // - Gen2: must be empty (not supported yet).
    Group<HostDeviceSocketBinding> host_device_socket_bindings;
};

struct ProgramAdvancedOptions {
    // (Fields other than the fabric connection and host-device socket fields are not listed yet.)

    // Invariant:
    // - Must not have repeated FabricConnectionsSpec::unique_id.
    Group<FabricConnectionsSpec> fabric_connections;

    FabricConnectionAdvancedOptions fabric_connection_options;

    // Invariant:
    // - Must not have repeated HostDeviceSocketParameter::unique_id.
    Group<HostDeviceSocketParameter> host_device_socket_parameters;
};
```
