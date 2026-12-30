# Porting CCL Ops to Metal 2.0 — Fabric Connections, Fabric Muxes, GlobalSemaphores and Sockets

> What a Metal 2.0 port adds for an op whose kernels send packets to other chips over the fabric (directly or through a fabric mux), synchronize through a `GlobalSemaphore`, or stream data through a `MeshSocket`, an `H2DSocket` or a `D2HSocket`. Read it alongside the [port recipe](../port/metal2_port.md) and [TTNN integration](ttnn_factory.md). It covers only what differs for these ops. Everything else in the recipe applies unchanged, including the syntax-swap invariant: the ported kernels send the same packets to the same places as the legacy ones.

## Read this first

**Audience:** the auditor and the porter of a CCL op: anything under `ccl/` or `experimental/ccl/`, and any other op whose factory calls a `tt::tt_fabric::append_*` helper, builds a fabric mux (`FabricMuxConfig`, `FabricMuxV2Config`), or passes a `GlobalSemaphore`'s `address()` or the config address of a `MeshSocket`, an `H2DSocket` or a `D2HSocket` to a kernel.

**What's covered, in one table.** Each unsupported row is an [Appendix A](../audit/metal2_audit.md#appendix-a-metal-20-feature-compatibility) entry, so the audit gates on it before a port starts.

| Legacy construct | Metal 2.0 | Where |
|---|---|---|
| Caller-supplied `GlobalSemaphore` (in `operation_attributes_t`) | `GlobalSemaphoreParameter` + binding; on a cache hit, the translated override supplies it again | [GlobalSemaphores](#globalsemaphores) |
| Op-allocated `GlobalSemaphore` (`WorkloadDescriptor::semaphores`) | `MeshWorkloadArtifacts::global_semaphores` | [Op-allocated](#op-allocated-globalsemaphores) |
| Kernel reads the semaphore's address from an argument (for `noc_semaphore_*`, fabric packet headers, helpers) | `GlobalSemaphore(global_sem::<name>).address()`; every use of the address unchanged | [Kernel side](#kernel-side-the-device-object) |
| Device-to-device `MeshSocket` config address → `create_{sender,receiver}_socket_interface(addr)` | `MeshSocketParameter` + binding; `create_{sender,receiver}_socket_interface(mesh_socket::<name>)`; on a cache hit, the translated override supplies it again | [MeshSockets](#meshsockets) |
| `H2DSocket` / `D2HSocket` config address → `create_{receiver,sender}_socket_interface(addr)` | `HostDeviceSocketParameter` + binding; `create_{receiver,sender}_socket_interface(host_device_socket::<name>)` | [Host-device sockets](#host-device-sockets) |
| `append_fabric_connection_rt_args` (one sender, or `FabricConnectionManager` with present-flags) | `FabricConnectionsSpec` + `FabricConnectionBinding` | [Fabric connections](#fabric-connections) |
| `append_routing_plane_connection_manager_rt_args` with one link per worker | the same, with several targets | [RoutingPlaneConnectionManager](#routingplaneconnectionmanager) |
| RPCM with auto-selected or per-route links | **Unsupported** | [Appendix A](../audit/metal2_audit.md#routingplaneconnectionmanager-with-per-route-or-auto-selected-links--unsupported) |
| Fabric mux: V1 (`FabricMuxConfig`, a `tt_fabric_mux.cpp` kernel, `fabric_mux_connection_{ct,rt}_args`) or V2 (`FabricMuxV2Config`, `add_fabric_mux_v2_to_program`) | `FabricMuxSpec` + `FabricMuxBinding`; the runtime adds the mux kernel and writes every mux arg | [Fabric muxes](#fabric-muxes) |
| `*FusedOpSignaler`, `GlobalCircularBuffer` | **Unsupported** | [Appendix A](../audit/metal2_audit.md#appendix-a-metal-20-feature-compatibility) |

**Program shape.** CCL factories build one program per mesh coordinate (a per-coordinate `create_descriptor`, or a `WorkloadDescriptor`), so they target [`MeshWorkloadSpecFactoryConcept`](ttnn_factory.md#per-coordinate-programs-meshworkloadspecfactoryconcept). Keep one `PerCoordProgram` per coordinate, with `range = ttnn::MeshCoordinateRange(coord)`. Fabric targets resolve per device, and a device at the end of a line simply has fewer connections in its own spec. Don't merge coordinates into wider ranges: that is an optimization, not port work. **A ported-from factory that already merges** (`merge_per_device_programs = true`, e.g. `dit_fused_distributed_rmsnorm`) ports only if the merge survives whole, per [TTNN integration](ttnn_factory.md#per-coordinate-programs-meshworkloadspecfactoryconcept): splitting it adds host dispatch work on every call, and a port must be performance-neutral. One `ProgramSpec` must resolve its fabric targets on every device of its range, and a kernel's bound sides are fixed per compiled program. So the legacy range ports as one entry only on a 1D fabric (2D targets are absolute peers) and only when every device in it has the same set of sides, as on a ring. `pad_per_device_runtime_args = true` is the cue that it doesn't: the legacy merge pads the devices with fewer connections. Otherwise stop. Fabric connection args that differ per device become framework-owned per-device run args on their own.

**Gen1 only.** Fabric connection and fabric mux bindings are rejected on 2nd-gen architectures, and the fabric calls of the device `GlobalSemaphore` exist only in kernels built with fabric enabled on Wormhole and Blackhole.

**The Device 2.0 gate and CCL kernels.** Raw `GlobalSemaphore` primitives, the fabric's device API (including `safe_get_noc_addr` from `tt_metal/fabric/hw/inc/noc_addr.h`), and calls the Device 2.0 migration marked `legacy primitive retained` do not fail the [Device 2.0 prerequisite](../audit/metal2_audit.md#device-20-prerequisite). Neither do the program semaphores a legacy [fabric mux](#fabric-muxes) client reads only to build and end its connection, because the port deletes them. Other Device 1.0 idioms (raw `noc_async_*` on hand-built addresses, address generators, other program semaphores by raw address) still do, including as arguments to a sanctioned call.

**Not a precedent:** `experimental/kda/qkv_causal_conv1d_silu` is already on `MeshWorkloadSpecFactoryConcept`, but it reaches the fabric through `tt::tt_metal::internal::compute_fabric_connection_rt_args`, an internal API that predates fabric connection specs. Don't copy it; use the specs below.

---

## GlobalSemaphores

A `GlobalSemaphore` is a user-managed resource, like a tensor: the program declares a parameter, a data-movement kernel binds it, and each execution supplies the object. The host headers are `workload/specification/global_semaphore_parameter.hpp`, `KernelSpec::global_semaphore_bindings` in `kernel_spec.hpp`, and `ProgramRunArgs::global_semaphore_args` in `program_run_args.hpp`.

```cpp
// Legacy (per coordinate):
writer_rt_args.push_back(static_cast<uint32_t>(operation_attributes.semaphore.address()));

// Metal 2.0:
spec.global_semaphore_parameters = {
    GlobalSemaphoreParameter{.unique_id = GlobalSemaphoreParamName{"out_ready"}}};
writer.global_semaphore_bindings = {GlobalSemaphoreBinding{
    .global_semaphore_parameter_name = GlobalSemaphoreParamName{"out_ready"}, .accessor_name = "out_ready"}};
run_params.global_semaphore_args = {
    {GlobalSemaphoreParamName{"out_ready"}, std::cref(operation_attributes.semaphore)}};
```

- **One parameter per distinct semaphore**, named for its role (`out_ready`, `barrier`). The address RTA, its index constant (`kSenderWriterSemaphoreAddr`), and any `// smuggled-rta-ok` comment on it drop with it ([Dropped Plumbing](../port/metal2_port.md#dropped-plumbing)).
- **A semaphore indexed out of a vector** (`semaphore.at(i)`) is still one parameter per element the kernel reads, each bound to `std::cref(semaphore.at(i))`. When the count isn't fixed per program, use one parameter per element of the count you were given; the count is already in the program hash, or the legacy op was wrong (record it, don't fix it).
- **A semaphore the kernel selects at run time** (`get_common_arg_val<uint32_t>(semaphore_0 + direction)` over a contiguous block of address args) becomes one parameter per slot and an array of their addresses indexed the same way: `const uint32_t sem_addrs[] = {GlobalSemaphore(global_sem::sem_0).address(), GlobalSemaphore(global_sem::sem_1).address()};` then `sem_addrs[direction]`. The selection expression is unchanged. Selection that isn't a plain index over the block has no mapping: stop.
- **An optional caller semaphore** (passed as address `0` plus a flag when absent) is a conditionally bound resource ([rule 6](../port/metal2_port.md#kernel-side-whitelist)): bind it only when present, and gate the kernel's uses on a host-emitted define (there is no `global_sem::get_token_if_present`). That makes presence a compile-time property, so it ports only if presence is already in the program hash (the default hash covers an `std::optional` attribute; check a custom hash). Otherwise stop.
- **Only data-movement kernels bind a `GlobalSemaphore`.** A compute kernel that reads one is [Appendix A](../audit/metal2_audit.md#globalsemaphore-in-a-compute-kernel--unsupported).
- **The argument is a non-owning reference,** resolved to the address when the run args are set. The object must outlive the program's executions, which a caller-supplied or parked semaphore does.

### Caller-supplied: rebind it in the override

Most CCL ops take their semaphores from the caller (`operation_attributes_t::semaphore`, a vector, or nested in a fused op's params). The legacy factory keeps them out of the program hash and patches the address in `override_runtime_arguments`, because a cache hit may bring a different semaphore. **Translate that patch, don't drop it:** the ported override returns `global_semaphore_args` alongside its other run args, on every hit.

```cpp
// Legacy override_runtime_arguments (per coordinate): patch the address in place.
args[kSenderWriterSemaphoreAddr] = operation_attributes.semaphore.address();

// Metal 2.0 override_runtime_arguments(attrs, tensor_args, ret, range):
tt::tt_metal::ProgramRunArgs run_args;
// ... the tensor args, as for any override (the override owns them) ...
run_args.global_semaphore_args = {
    {GlobalSemaphoreParamName{"out_ready"}, std::cref(attrs.semaphore)}};
return run_args;
```

The adapter accepts a binding to a caller semaphore only from a factory that has an override; without one it throws at the cache miss, because the hit would keep the miss's address. **It checks only that the override exists, not what it returns:** an override that forgets a caller semaphore keeps the miss's address silently. Put every caller-semaphore parameter in `global_semaphore_args` on every hit. So:

- **The legacy factory patches the semaphore in its override** → the case above. No device-op edit.
- **The legacy factory doesn't re-apply the semaphore on a hit** → the audit gates on it ([Appendix A](../audit/metal2_audit.md#caller-globalsemaphore-not-re-applied-on-a-cache-hit--unsupported)). If the legacy hit takes the fast path, the op keeps a stale address today and the fix is the op owner's; if it re-runs the factory (a descriptor factory with no `Buffer*` bindings), the op is correct and the port would have to add an override, which the recipe doesn't cover yet.
- **Don't add `operation_attributes_t::global_semaphores`.** The adapter rebinds semaphores held there by itself, without an override, but adding the field is a device-op edit the port doesn't make. If the device op already has it, bind to its elements and the adapter does the rest.
- **The WRAP shape.** Some factories exist only to make that patch: a `legacy (MeshWorkload)` struct whose `create_mesh_workload` delegates to `DescriptorMeshWorkloadAdapter<Inner>` and whose `override_runtime_arguments` re-applies semaphore addresses (e.g. `SemaphoreArgPatch`, `record_semaphore_arg_slot`, `apply_semaphore_arg_patch`). Port the inner factory's `create_workload_descriptor` (or `create_descriptor`) as the `create_mesh_workload_artifacts`, move the wrapper's patch into the Metal 2.0 override as above, and give the ported factory the wrapper's struct name so `program_factory_t` is unchanged. The wrapper body, the inner legacy entry point, and the patch helpers are dropped plumbing.

### Op-allocated GlobalSemaphores

A factory that allocates a semaphore in its body (`ttnn::global_semaphore::create_global_semaphore`) parks the result where the program cache keeps it. Legacy uses `WorkloadDescriptor::semaphores`, so these factories are already per-coordinate and target `MeshWorkloadSpecFactoryConcept`:

```cpp
// Legacy:
auto sem = ttnn::global_semaphore::create_global_semaphore(mesh_device, cores, 0, BufferType::L1);
tt::tt_metal::distributed::Synchronize(mesh_device, std::nullopt, sub_device_ids);
workload_descriptor.semaphores.push_back(sem);
// ... sem.address() into the kernels' runtime args ...

// Metal 2.0:
MeshWorkloadArtifacts artifacts;
artifacts.global_semaphores.push_back(
    ttnn::global_semaphore::create_global_semaphore(mesh_device, cores, 0, BufferType::L1));
tt::tt_metal::distributed::Synchronize(mesh_device, std::nullopt, sub_device_ids);
// Fill global_semaphores completely before taking references: growing the vector moves its elements.
const auto& sem = artifacts.global_semaphores.back();
// ... per coordinate: a GlobalSemaphoreParameter, bindings, and std::cref(sem) in run_params ...
```

- **Keep the allocation call and the `Synchronize` exactly as legacy has them,** every argument included. Don't swap `ttnn::global_semaphore::create_global_semaphore` for `tt::tt_metal::CreateGlobalSemaphore`: they write the initial value through different command queues.
- **Parked semaphores keep their address,** so a cache hit needs nothing for them. A factory that mixes both kinds rebinds only the caller's in its override.
- **Conditional allocation** (allocate only when the caller passed none) ports as written: the same condition picks which object the `std::cref` refers to.

## Kernel side: the device object

The kernel constructs a `GlobalSemaphore` from its binding token and takes the address from it. Every use of the address stays exactly as it is. Include `api/dataflow/global_semaphore.h`.

```cpp
// Legacy:
uint32_t out_ready_addr = get_arg_val<uint32_t>(arg_idx++);

// Metal 2.0:
uint32_t out_ready_addr = GlobalSemaphore(global_sem::out_ready).address();
```

- **Change nothing downstream.** Packet headers, `fabric_*` calls, helpers in or outside the op directory, `noc_semaphore_*` on the address: all stay as legacy has them. `address()` returns the value the host's `GlobalSemaphore::address()` put in the legacy argument, so the kernel computes exactly what it did.
- **Don't convert uses to the object's methods in the port.** The methods (`wait`, `up`, `set_multicast`, the fabric `up` overloads, …) are the form for new code, but converting is not a syntax swap: some add a fence or a barrier the legacy code didn't have, and the fabric ones fill packet headers differently. That's a separate, measured change, not port work.
- **One construction per semaphore,** where the legacy kernel read the argument, keeping the legacy variable's name.
- **Don't call `GlobalSemaphore(uint32_t)`** in a ported kernel. That constructor is for non-Metal-2.0 kernels, and reaching it means the address is still an argument.
- **Program semaphores are separate.** A program `Semaphore` (`get_semaphore(id)`, `SemaphoreSpec`) ports per the recipe; only the `GlobalSemaphore` rows above change.

## MeshSockets

A device-to-device `MeshSocket` is a user-managed resource, like a `GlobalSemaphore`: the program declares a parameter, one data-movement kernel on each endpoint node binds it, and each execution supplies the object. The declarations are experimental and live in advanced options: `ProgramSpec::advanced_options.mesh_socket_parameters`, `KernelSpec::advanced_options.mesh_socket_bindings`, and `ProgramRunArgs::advanced_options.mesh_socket_args` (`experimental/metal2_host_api/mesh_socket_parameter.hpp`, `advanced_options.hpp`).

```cpp
// Legacy (per coordinate, per endpoint core):
writer_rt_args.push_back(mesh_socket.get_config_buffer()->address());

// Metal 2.0:
using namespace tt::tt_metal::experimental;
spec.advanced_options.mesh_socket_parameters = {
    MeshSocketParameter{.unique_id = MeshSocketParamName{"socket"}}};
writer.advanced_options.mesh_socket_bindings = {MeshSocketBinding{
    .mesh_socket_parameter_name = MeshSocketParamName{"socket"}, .accessor_name = "socket"}};
run_params.advanced_options.mesh_socket_args = {
    {MeshSocketParamName{"socket"}, std::cref(operation_attributes.mesh_socket)}};
```

- **One parameter per distinct socket**, named for its role. The address RTA, its index constant (`send_async_writer_socket_config_addr_arg_index`), and its `// smuggled-rta-ok` comment drop with it ([Dropped Plumbing](../port/metal2_port.md#dropped-plumbing)).
- **One binding kernel per node.** The kernel that read the legacy address binds the socket. Every node of that kernel must be an endpoint core of the socket on every device of the program; the run args are rejected otherwise.
- **The address is `get_config_buffer_address()`.** It equals `get_config_buffer()->address()` unless the socket's config buffer uses per-core allocation. If the legacy factory passes `->address()` for a per-core socket, the port changes the value: stop and report it.
- **The argument is a non-owning reference,** resolved to the address when the run args are set. The socket must outlive the program's executions, which a caller-supplied socket does.

### Caller-supplied: rebind it in the override

The legacy factory keeps the socket out of the program hash and patches its config address in `override_runtime_arguments`, because a cache hit may bring a different socket. **Translate that patch:** the ported override returns `advanced_options.mesh_socket_args` alongside its other run args, on every hit.

```cpp
// Legacy override_runtime_arguments (per coordinate, per endpoint core):
args[send_async_writer_socket_config_addr_arg_index] = mesh_socket.get_config_buffer()->address();

// Metal 2.0 override_runtime_arguments(attrs, tensor_args, ret, range):
tt::tt_metal::ProgramRunArgs run_args;
// ... the tensor args, as for any override (the override owns them) ...
run_args.advanced_options.mesh_socket_args = {
    {MeshSocketParamName{"socket"}, std::cref(attrs.mesh_socket)}};
return run_args;
```

**The adapter doesn't rebind a socket and doesn't check for one.** A factory that binds a socket without an override, or with an override that omits it, keeps the miss's socket on every hit, with no error.

### Kernel side

The kernel builds its socket interface from the binding token. Every other socket call stays as it is. `api/socket_api.h` already declares the token overloads.

```cpp
// Legacy:
uint32_t socket_config_addr = get_arg_val<uint32_t>(arg_idx++);
SocketSenderInterface sender_socket = create_sender_socket_interface(socket_config_addr);

// Metal 2.0:
SocketSenderInterface sender_socket = create_sender_socket_interface(mesh_socket::socket);
```

- **Use the overload that the legacy kernel used:** `create_sender_socket_interface` for a sender socket, `create_receiver_socket_interface` for a receiver socket.
- **Change nothing downstream.** Page-size setup, `socket_reserve_pages`, `socket_push_pages`, `socket_wait_for_pages`, `socket_pop_pages`, `fabric_socket_notify_*` and the rest stay as legacy has them.

## Host-device sockets

An `H2DSocket` carries data from the host to one node, and a `D2HSocket` carries data from one node to the host. The program declares a parameter with the type of the socket, one data-movement kernel binds it, and the run args supply the object. The declarations are experimental and live in advanced options (`experimental/metal2_host_api/host_device_socket_parameter.hpp`, `advanced_options.hpp`).

```cpp
// Legacy (the config address is a kernel argument):
writer_compile_args = {h2d_socket.get_config_buffer_address(), ...};

// Metal 2.0:
using namespace tt::tt_metal::experimental;
spec.advanced_options.host_device_socket_parameters = {HostDeviceSocketParameter{
    .unique_id = HostDeviceSocketParamName{"socket"},
    // For a D2HSocket: HostDeviceSocketParameter::D2H{}
    .type = HostDeviceSocketParameter::H2D{.mode = h2d_socket.get_h2d_mode()}}};
writer.advanced_options.host_device_socket_bindings = {HostDeviceSocketBinding{
    .host_device_socket_parameter_name = HostDeviceSocketParamName{"socket"}, .accessor_name = "socket"}};
run_params.advanced_options.host_device_socket_args = {
    {HostDeviceSocketParamName{"socket"}, std::cref(h2d_socket)}};
```

The kernel builds its socket interface from the binding token. The address argument drops ([Dropped Plumbing](../port/metal2_port.md#dropped-plumbing)).

```cpp
// Legacy:
SocketReceiverInterface receiver_socket = create_receiver_socket_interface(socket_config_addr);

// Metal 2.0 (for a D2HSocket: SocketSenderInterface, create_sender_socket_interface):
SocketReceiverInterface receiver_socket = create_receiver_socket_interface(host_device_socket::socket);
```

- **Always set `.type`.** A parameter without it declares an `H2DSocket` in `HOST_PUSH` mode.
- **One program, one kernel, one node.** The socket has one endpoint core. Return one `PerCoordProgram`, for the socket's device coordinate. Return no entry for a coordinate where the legacy factory returns an empty descriptor. The binding kernel has one thread and runs only on the endpoint core.
- **The socket and the op's tensors must be on the same `MeshDevice` object.** The run args are rejected otherwise, also when one is on a submesh of the other. If the legacy op accepts such a socket, record the change in the port report.
- **Don't change the program hash, and add no override for the socket.** The legacy hash contains the config address, so a socket at a different address is a cache miss. Leave the address there ([The cache key](ttnn_factory.md#the-cache-key-leave-the-custom-hash-alone)): the adapter doesn't rebind a socket on a hit.
- **Change nothing downstream in the kernel.** The other socket calls, the PCIe reads and writes, and any argument that selects the `H2DMode` keep their legacy behavior.

## Fabric connections

A fabric connection is one kernel instance's use of one fabric router. The program declares a matrix of them, a data-movement kernel binds it, and the runtime allocates the connection's semaphores and writes its args. These are framework-owned args, so the legacy connection RTAs disappear from the kernel's argument list. The declarations are experimental and live in advanced options: `ProgramSpec::advanced_options.fabric_connections` and `KernelSpec::advanced_options.fabric_connection_bindings` (`experimental/metal2_host_api/fabric_connections_spec.hpp`, `advanced_options.hpp`). Read the header's PLACEMENT and KERNEL ACCESS notes before you start.

**Key facts the mapping rests on:**
- **One spec, one link per node.** A `FabricConnectionsSpec` has `targets` and `links` (`Table<NodeCoord, uint32_t>`: each worker core and the link it uses for *every* target). Each node of a binding kernel must be in `links`, and each node in `links` must run a binding kernel. A kernel whose nodes don't all connect is split into a binding `KernelSpec` and a non-binding one.
- **Targets by fabric mode.** `Fabric1DTargets` (routing directions) on a 1D fabric; `Fabric2DTargets` (peer `FabricNodeId`s) on a 2D fabric. The wrong kind is rejected, so the factory picks by `tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device))`.
- **The binding token** (`fabric::<accessor_name>`) has one slot per target, in `targets` order. A kernel source bound on some devices and not others looks it up with `fabric::get_token_if_present<"<accessor_name>">()`, which is `nullptr` where it isn't bound.
- **`FABRIC_2D` is defined for a kernel that binds a fabric connection or a [fabric mux](#fabric-muxes), exactly when the fabric is 2D.** A kernel that binds neither does not get it. A legacy define the op sets by hand is harmless; leave it. Legacy `append_fabric_connection_rt_args` and the legacy mux client helpers (`fabric_mux_connection_{ct,rt}_args`, `FabricMuxV2Config::append_client_connection_rt_args`) never defined it. The legacy RPCM appender (`append_routing_plane_connection_manager_rt_args` with a kernel id) did, so an RPCM kernel sees no change. For the others, find `#if defined(FABRIC_2D)` code that the kernel executes (in its own source, or in a helper it calls) and that the legacy factory compiled *without* the define on a 2D fabric. That code switches branches under the port. If you find it, stop and report it. Branches the kernel never reaches don't count, and the binding's own word layout (`edm_fabric_worker_adapters.hpp`) is meant to switch. Only an op that runs on a 2D fabric is affected.

### Resolving a legacy peer to a target

Legacy helpers take a destination `FabricNodeId`. On a 2D fabric that is the target as is. On a 1D fabric, legacy `append_fabric_connection_rt_args` picks **the first direction, in the order N, S, E, W, Z, in which the peer is an immediate neighbour**: a workaround for routing tables without wraparound links. Reproduce exactly that. Don't use `pipeline_get_forwarding_direction`, which follows the routing tables and can choose the long way round on a ring's wrap.

```cpp
// Same resolution as legacy append_fabric_connection_rt_args (tt_metal/fabric/fabric.cpp).
tt::tt_metal::experimental::FabricTargets fabric_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    using tt::tt_fabric::RoutingDirection;
    if (tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(mesh_device))) {
        return tt::tt_metal::experimental::Fabric2DTargets{peer};
    }
    for (const auto direction :
         {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W, RoutingDirection::Z}) {
        const auto neighbours = tt::tt_fabric::pipeline_get_chip_neighbors(mesh_device, self, direction);
        const auto it = neighbours.find(*peer.mesh_id);
        if (it != neighbours.end() && std::ranges::find(it->second, peer.chip_id) != it->second.end()) {
            return tt::tt_metal::experimental::Fabric1DTargets{direction};
        }
    }
    TT_THROW("Could not find any forwarding direction from {} to {}", self, peer);
}
```

Put it in the factory file, inside `namespace { namespace CMAKE_UNIQUE_NAMESPACE { … } }`, and call it as `CMAKE_UNIQUE_NAMESPACE::fabric_target`. `ccl/` and `experimental/ccl/` are unity builds, which merge the anonymous namespaces of the factories they batch together, so a second port with a plain anonymous-namespace `fabric_target` is a redefinition whenever the two land in one unity batch; CMake gives each source its own `CMAKE_UNIQUE_NAMESPACE` (`eltwise/ternary`'s factory uses the same idiom). Headers: `<tt-metalium/experimental/fabric/fabric.hpp>` and `<tt-metalium/experimental/fabric/pipeline_builder.hpp>`.

### One sender, or a FabricConnectionManager

The dominant legacy pattern: per worker core, a present-flag and the connection args for each side, read on device by `FabricConnectionManager::build_from_args`.

```cpp
// Legacy (per coordinate, per worker core `core` on link `link`):
writer_rt_args.push_back(forward_node.has_value());
if (forward_node) {
    tt::tt_fabric::append_fabric_connection_rt_args(
        *mesh_device, self_node, *forward_node, link, desc, core, writer_rt_args);
}
writer_rt_args.push_back(backward_node.has_value());
if (backward_node) { /* the same, with *backward_node */ }
```

Metal 2.0 gives **each side its own one-target spec**, declared and bound only on the devices that have that side. Each side's `links` lists exactly the worker cores whose legacy present-flag for that side was 1, with the link the legacy loop gave them. When every writer core opens both sides, both specs share one table, as below:

```cpp
using namespace tt::tt_metal::experimental;
tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> links;   // writer cores that open this side, and their links
for (uint32_t link = 0; link < num_links; ++link) { links.emplace(worker_cores[link], link); }

auto add_side = [&](const char* name, tt::tt_fabric::FabricNodeId peer) {
    spec.advanced_options.fabric_connections.push_back(FabricConnectionsSpec{
        .unique_id = FabricConnectionsSpecName{name},
        .targets = CMAKE_UNIQUE_NAMESPACE::fabric_target(*mesh_device, self_node, peer),
        .links = links});
    writer.advanced_options.fabric_connection_bindings.push_back(FabricConnectionBinding{
        .fabric_connections_spec_name = FabricConnectionsSpecName{name}, .accessor_name = name});
};
if (forward_node) { add_side("forward", *forward_node); }
if (backward_node) { add_side("backward", *backward_node); }
```

```cpp
// Legacy kernel:
auto fabric_connection = FabricConnectionManager::build_from_args<
    FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg_idx);

// Metal 2.0 kernel:
auto fabric_connection = FabricConnectionManager::build_from_optional_bindings<
    FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(
    fabric::get_token_if_present<"forward">(), fabric::get_token_if_present<"backward">());
```

- **Cores that open different sides** (one worker per direction, e.g. `all_reduce_async`): each side's spec lists only its own cores, and the writer splits into one `KernelSpec` per distinct set of sides (same source; each binds the sides its cores open). The kernel's `build_from_optional_bindings` line works unchanged in every split. Sharing one `links` table here would put two connections on one router, which the exclusive-link check rejects.
- **Use two one-target specs even on a ring,** where both sides always exist. It's the same kernel code on every device, and it also covers a side that uses a different link from the other.
- **A single sender:** `WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx)` → `WorkerToFabricEdmSender::build_from_binding(fabric::<name>)`, with a one-target spec. A kernel that reads its own present-flag first (`if (get_arg_val<uint32_t>(i++)) { …build_from_args… }`) tests the token instead: `if (const auto* t = fabric::get_token_if_present<"<name>">()) { …build_from_binding(*t)… }`.
- **Only the connection args go.** The flags and connection words leave the kernel's runtime args; every other argument becomes named per [rule 4](../port/metal2_port.md#kernel-side-whitelist), so the positional cursor that used to skip past the connection args goes too.
- **Several worker cores share one spec** (one entry each in `links`). A kernel that opens connections on some of its cores and not others is split per the header's rule.

### RoutingPlaneConnectionManager

```cpp
// Legacy:
tt::tt_fabric::append_routing_plane_connection_manager_rt_args(
    *mesh_device, self_node, dst_nodes, {link}, desc, kernel_id, core, rt_args, api_type);
// kernel: open_connections(mgr, num_connections, arg_idx);

// Metal 2.0: one spec, one target per route in the legacy order.
// kernel: open_connections<NOC>(mgr, fabric::<name>);
```

- **Kernel calls keep their template arguments:** `open_connections<NOC>(mgr, n, idx)` → `open_connections<NOC>(mgr, fabric::<name>)`; `RoutingPlaneConnectionManager::build_from_args<mode, NOC>(idx, n)` → `build_from_binding<mode, NOC>(fabric::<name>)` (its default mode only builds, while `open_connections` opens).
- **Targets** are the legacy `dst_nodes` in the same order, resolved per [above](#resolving-a-legacy-peer-to-a-target); slot `i` of the token is route `i`. The direction overload (a list of `eth_chan_directions`, skipping absent neighbours, returning the count it built) becomes the neighbours present on that device, in the same order: directions on a 1D fabric, the neighbour nodes on a 2D fabric. The legacy count is the token's `num_targets()`. A device with no routes doesn't declare the spec (a spec with no targets is rejected).
- **Links:** the port carries only a single explicit link (`{link}`, or the same value for every route). An empty list (auto-select per route) or different links per route is [Appendix A](../audit/metal2_audit.md#routingplaneconnectionmanager-with-per-route-or-auto-selected-links--unsupported).
- **`sem_args_are_l1_addresses = true`** (the caller-supplied-semaphore variant) has no Metal 2.0 form: stop.
- The legacy `api_type` sets an `API_TYPE_*` define that no ttnn kernel reads; it drops.

### What the runtime checks that legacy didn't

The program now fails at build time where legacy may have silently misrouted:
- **No neighbour in a direction** (an edge device given that target). The fix is the per-coordinate spec listing only the sides it has, as above.
- **Two connections of one program on the same (direction, link) of a device.** A fabric mux's connection counts as one. Legacy configurations reach this on a 2-device ring (forward and backward are the same chip), with a duplicated cluster axis, or with more links than a direction forwards. First check that each `FabricMuxSpec` uses the link that legacy passed ([Fabric muxes](#fabric-muxes)). **Don't set `fabric_connection_options.disable_exclusive_fabric_link_check`** to make it pass. The header allows it only when the op's kernels serialize their use of the shared router; whether they do is the op owner's call, not a port decision. Report the configuration as a finding.
- **Semaphores per node:** each target uses two program semaphores on its node. Legacy allocated the same ones; a failure here means the spec's `links` covers more nodes than legacy connected.

## Fabric muxes

A fabric mux lets several kernel instances share one fabric connection. Legacy builds it by hand: a `FabricMuxConfig` (V1) or `FabricMuxV2Config` (V2), the mux kernel on a core of its own, the mux's L1 map, and the connection args of each client core. In Metal 2.0 the mux is a program-scope resource: the program declares a `FabricMuxSpec`, data-movement kernels bind it, and the runtime adds the mux kernel, places its map, allocates the mux semaphores and writes every mux arg. **Each instance of a binding kernel is one mux client.** The declarations are experimental and live in advanced options: `ProgramSpec::advanced_options.fabric_muxes` and `KernelSpec::advanced_options.fabric_mux_bindings` (`experimental/metal2_host_api/fabric_mux_spec.hpp`, `advanced_options.hpp`). Read the header's Mux Server and Mux Client notes before you start.

```cpp
// Legacy V1 (per coordinate, per mux):
tt::tt_fabric::FabricMuxConfig mux_config(/* clients, buffers per client, buffer size, ... */);
mux_config.place_in_program_local_l1(desc, mux_cores);
// ... a tt_fabric_mux.cpp kernel on mux_core, with
//     mux_config.get_fabric_mux_run_time_args(*mesh_device, self_node, peer, link, desc, mux_core) ...
// ... per client core: fabric_mux_connection_ct_args / fabric_mux_connection_rt_args(valid, is_termination_master, ...) ...

// Metal 2.0:
using namespace tt::tt_metal::experimental;
const uint8_t legacy_num_buffers = static_cast<uint8_t>(num_buffers_per_client);  // V1 maps 0 to 8
spec.advanced_options.fabric_muxes.push_back(FabricMuxSpec{
    .unique_id = FabricMuxSpecName{"mux_l0_fwd"},
    .node = mux_core,
    .target = CMAKE_UNIQUE_NAMESPACE::fabric_mux_target(*mesh_device, self_node, peer),
    .link = link,  // the link legacy passed to get_fabric_mux_run_time_args
    .num_buffers_per_client = legacy_num_buffers == 0 ? uint8_t{8} : legacy_num_buffers,
    .version_specific_config = FabricMuxSpecV1Config{
        .termination_master = {.kernel = tt::tt_metal::KernelSpecName{"writer_l0_fwd"}, .node = master_core}}});
writer_l0_fwd.advanced_options.fabric_mux_bindings = {FabricMuxBinding{
    .fabric_mux_spec_name = FabricMuxSpecName{"mux_l0_fwd"}, .accessor_name = "mux"}};
```

A mux has one target, so `fabric_mux_target` takes the single target that [`fabric_target`](#resolving-a-legacy-peer-to-a-target) resolves. Both legacy mux kinds reach their router through `append_fabric_connection_rt_args`, so the resolution is the same. Put it next to `fabric_target`, in the same `CMAKE_UNIQUE_NAMESPACE`:

```cpp
tt::tt_metal::experimental::FabricTarget fabric_mux_target(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_fabric::FabricNodeId self,
    tt::tt_fabric::FabricNodeId peer) {
    return std::visit(
        [](const auto& targets) -> tt::tt_metal::experimental::FabricTarget { return targets.front(); },
        fabric_target(mesh_device, self, peer));
}
```

- **One spec per legacy mux that has a client,** declared only on the devices where legacy built it.
  - `node` is the legacy mux core.
  - `target` is the legacy mux's peer.
  - `link` is the link value that legacy passed when it connected the mux to its router (`get_fabric_mux_run_time_args` for V1, `add_fabric_mux_v2_to_program` for V2). It is not always the loop index that picks the mux core. Copy the legacy expression.
  - `num_buffers_per_client` is the buffer count that the legacy mux actually used. **V1:** the legacy mux's `get_num_buffers(FULL_SIZE_CHANNEL)`. The `FabricMuxConfig` constructor casts the count to `uint8_t` and changes 0 to 8, and `FabricMuxSpec` rejects 0. So cast the legacy count to `uint8_t`, and pass 8 if the result is 0, as in the example. Do this in every V1 port, also when the count comes from the user. **V2:** the `num_buffers_per_channel` passed to the `FabricMuxV2Config` constructor, as it is. `FabricMuxV2Config` already rejects 0.
- **A legacy mux with no client is not declared:** the runtime rejects a mux that no kernel binds.
- **Keep the version:** `FabricMuxConfig` becomes `FabricMuxSpecV1Config`, and `FabricMuxV2Config` becomes `FabricMuxSpecV2Config`. They run different mux kernels, so changing the version is not port work.
- **The NOC is the only kernel setting to carry.** A legacy V1 mux kernel's `.noc` becomes `V1Config::noc`, and a V2 `forwarder_noc` becomes `V2Config::forwarder_noc` (`RISCV_0_default` is `NOC_0`, `RISCV_1_default` is `NOC_1`). The runtime uses the processor, `noc_mode` and `opt_level` that the legacy factories set, so those drop.
- **The runtime sizes the mux from its clients:** one channel per binding kernel instance, with the default fabric channel buffer size and no header-only channels. A factory that computes the buffer count keeps that code and passes its result to `num_buffers_per_client`. This includes a count scaled by the client count and a count shrunk until the map fits in L1. Give that code the client count that the runtime will use: the number of instances of the kernels that bind the mux.
- **The V1 termination master** is the legacy client with `is_termination_master` set: the `KernelSpec` that holds that core after the [split](#client-kernels-one-kernelspec-per-client-set), and the core. V2 has none.
- **A factory that picks the mux or a direct connection when it builds the program** ports as one factory. The same condition declares `FabricMuxSpec`s on one path and `FabricConnectionsSpec`s on the other.
- **The mux core belongs to the mux.** No kernel, `SemaphoreSpec` or DFB of the program may include it, and two muxes can't share a core. Legacy already kept its kernels off the mux core. A semaphore or CB range that is a bounding box must still exclude it. If it doesn't, the program is rejected: stop and report it.
- **What the runtime now owns is [Dropped Plumbing](../port/metal2_port.md#dropped-plumbing):**
  - the `FabricMuxConfig` / `FabricMuxV2Config` used to build the mux, and `place_in_program_local_l1`;
  - the mux kernel and its args (`get_fabric_mux_run_time_args`, `add_fabric_mux_v2_to_program`);
  - the client semaphores (per core, grid-wide, or a `termination_master_semaphore_id`);
  - the client CT and RT args, whichever helper wrote them: `ttnn::ccl::fabric_mux_connection_{ct,rt}_args` (V1), `FabricMuxV2Config::append_client_connection_rt_args` (V2), or an op's own copy of these.
- **Nothing to rebind for the mux itself on a cache hit.** A mux has no run args, and the runtime keeps the mux args itself. The args of the split client kernels follow [the cache-hit contract](ttnn_factory.md#the-cache-hit-contract).

### Client kernels: one KernelSpec per client set

The client set of a mux is exactly the nodes of the kernels that bind it, and the V1 termination master waits for all of them. A legacy writer often runs on the cores of several muxes, every link and direction, and gives each core its own mux in its runtime args, or a `valid = 0` flag when the core has none. Split it, as for fabric connections:

- **One `KernelSpec` per set of cores that use the same muxes,** with the same source. Usually that is one per (link, direction). A kernel binds several muxes when each of its cores uses all of them.
- **Cores that legacy gave no mux** (`valid = 0`, line ends) go in a `KernelSpec` that binds no mux. As clients, they would get a channel and would have to end it.
- **Kernels that do not split keep the cores that legacy gave them.** Make the `WorkUnitSpec`s from the result, per [Planned Spec Shape](../port/metal2_port.md#planned-spec-shape): one for each distinct set of `KernelSpec`s that run on a node. When more than one kernel splits, a node's set holds the split of each kernel that covers that node. Record the legacy and ported kernel-binary counts in the plan's Planned Spec Shape.
- **A kernel that keeps its muxes in an array by direction.** Legacy appends one client block for each neighbour. The kernel reads the blocks in its direction order.
  1. Bind each mux under an accessor for its legacy direction slot (`mux_d0`, `mux_d1`, …).
  2. Build the array from the tokens. Use `v2::` for a V2 mux.
  3. Keep the loop and its direction test. A token is present only where legacy appended a block.

```cpp
constexpr std::array mux_tokens = {
    fabric_mux::v1::get_token_if_present<"mux_d0">(), fabric_mux::v1::get_token_if_present<"mux_d1">(),
    fabric_mux::v1::get_token_if_present<"mux_d2">(), fabric_mux::v1::get_token_if_present<"mux_d3">()};
```

- **The shared source looks the token up:** `fabric_mux::v1::get_token_if_present<"<accessor_name>">()` (or `v2::`), which is `nullptr` on a split that doesn't bind it. The legacy `valid` flag becomes the null test. The buffer count is a template argument, so give the unbound split a constant:

```cpp
constexpr auto* mux_token = fabric_mux::v1::get_token_if_present<"mux">();
constexpr uint8_t mux_num_buffers = mux_token != nullptr ? mux_token->num_buffers_per_client() : 1;
```

- **In a source that a binding split and a non-binding split share, use the pointer everywhere the [Kernel side](#kernel-side-the-mux-client) example uses the token.** If every split binds the mux under the same name, use the token directly. The lookup returns a typed `nullptr`, so `*mux_token` compiles on a split that does not bind the mux. Pick the form that matches the legacy kernel:
  - **A valid flag:** keep the legacy test as the null test.

    ```cpp
    if (mux_token != nullptr) {
        mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<mux_num_buffers>(*mux_token);
        // ... connect, as legacy ...
    }
    // ... at the end, under the same test:
    if (mux_token != nullptr) {
        tt::tt_fabric::fabric_client_disconnect(mux);
        tt::tt_fabric::fabric_endpoint_terminate(*mux_token);
    }
    ```

  - **A V2 sender built before any valid test:** declare `FabricMuxV2Sender<…> mux{};`, then build it inside `if (const auto* t = fabric_mux::v2::get_token_if_present<"mux">()) { mux = …::build_from_binding(*t); }`.
  - **A runtime condition in place of a valid flag** (for example, a return when the direction has no neighbour): keep the condition, and dereference the lookup after it: `build_from_binding(*fabric_mux::v2::get_token_if_present<"mux">())`.
  - **A mux path and a direct-connection path in one source** (`if constexpr (use_mux)`): use `get_token_if_present` for both tokens. A token name written directly does not compile where it is not bound, even inside a discarded `if constexpr` branch.

### Kernel side: the mux client

The client builds its sender from the binding token. Connect, send and disconnect stay as legacy has them. The V1 termination branch becomes one call.

```cpp
// Legacy V1:
bool mux_connection_valid = get_arg_val<uint32_t>(arg_idx++) == 1;
// ... the mux's CT args and the rest of the client's mux RT args ...
auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<fabric_mux_num_buffers_per_channel>(
    fabric_mux_x, fabric_mux_y, /* ... */, fabric_mux_l1_base);
tt::tt_fabric::fabric_client_connect(mux);
// ... sends ...
tt::tt_fabric::fabric_client_disconnect(mux);
if (is_termination_master) {
    noc_semaphore_wait(termination_sync_ptr, num_mux_clients - 1);
    tt::tt_fabric::fabric_endpoint_terminate(fabric_mux_x, fabric_mux_y, fabric_mux_l1_base + termination_signal_offset);
} else {
    noc_semaphore_inc(termination_master_sync_noc_addr, 1);
    noc_async_atomic_barrier();
}

// Metal 2.0 V1:
constexpr auto token = fabric_mux::v1::mux;
auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux<token.num_buffers_per_client()>(token);
tt::tt_fabric::fabric_client_connect(mux);
// ... sends, unchanged ...
tt::tt_fabric::fabric_client_disconnect(mux);
tt::tt_fabric::fabric_endpoint_terminate(token);

// Legacy V2:
auto mux = tt::tt_fabric::FabricMuxV2Sender<EAGER_STAGING>::build_from_args(mux_arg_idx);

// Metal 2.0 V2 (open(), the sends and close() unchanged):
auto mux = tt::tt_fabric::FabricMuxV2Sender<EAGER_STAGING>::build_from_binding(fabric_mux::v2::mux);
```

- **The kernel must end every client it binds, on every path,** or the runtime is left in an undefined state with no error. V1: disconnect it if it is connected, then `fabric_endpoint_terminate(token)`. V2: `open()`, then `close()`. Legacy ended only valid clients, which is the same set after the split. A return before the connect is correct only on a split that binds no mux. If it can happen on a binding split, stop and report it.
- **`fabric_endpoint_terminate(token)` replaces the whole termination branch,** on the master and on the other clients. The master's wait, the other clients' increment, the termination-sync semaphore and the client count drop. A branch that ends several muxes at once, through one shared termination-sync semaphore, becomes one call per bound mux.
- **Keep the legacy template arguments.** A buffer count that was a mux CT arg (`fabric_mux_num_buffers_per_channel`) becomes `token.num_buffers_per_client()`. `EAGER_STAGING` stays as it is. A mux CT arg that only fed the legacy builder, or the parse of the client's mux args, drops with them. This is also true where it is a template parameter of an op wrapper.
- **An op's own helper that reads the mux client args from an arg cursor** takes the token, or the `get_token_if_present` pointer, in place of the cursor. The helper's fields, parameters and template arguments that held dropped args go with them. This includes a buffer-size parameter, because the binding supplies the buffer size. A helper that ends the client becomes `fabric_client_disconnect` plus `fabric_endpoint_terminate(token)`. Every other part of the helper stays.
- **A helper, header or host builder that an op which stays legacy also uses** does not change in place. Fork it per [Caution: Porting a shared kernel](port_patterns.md#caution-porting-a-shared-kernel), and make the mux changes in the fork. Look for these users in the headers that the kernel includes and in the host builders that the factory calls, not only in the kernel file names.
- **The V1 builder waits until the mux is ready,** as the legacy program-local builder did. The `fabric_mux_l1_base` output and the mux's address and offset args drop.
- **Change nothing else.** `fabric_client_connect_start` / `_finish`, the sends, the barriers before disconnect, and any wait for free mux slots stay as legacy has them. The kernel's fabric includes (`tt_fabric_mux_interface.hpp`, `tt_fabric_mux_v2_sender.hpp`) already bring in the token type. Apply the [`FABRIC_2D` check](#fabric-connections) to every split that binds a mux.

## Verifying a CCL port

- **Hardware.** A CCL op's tests need a multi-device mesh, often more devices than one card has. Read the shapes the tests ask for (their `mesh_device` parameters and skip conditions) rather than guessing. `all_to_all_async`, for one, turns a 2-device `Ring` into `Linear` and then rejects it, so its tests need a 1×8 ring, and on an N300 every one skips, which checks nothing ([a skip is not a pass](../port/metal2_port.md#run-tests)). The auditor names the smallest mesh in the brief, so the invoker can book it.
- **Watcher.** If the device fails to open with `idle_erisc.elf … overflows region`, set `TT_METAL_WATCHER_DISABLE_ETH=1` and reset the card ([Watcher](workspace_setup.md#watcher--on-for-every-test-run)).
- **Mock devices don't stand in** (as of November 2026). Under a mocked T3K or 8×P150, the CCL tests tried so far fail in their own setup (the sub-device manager, or `tilize` in `from_torch`) before the op runs.

## Unsupported today

Summarized here; the recognition signals are in [Appendix A](../audit/metal2_audit.md#appendix-a-metal-20-feature-compatibility).

- **Different links for the targets of one RPCM**, including auto-selected links.
- **A `GlobalSemaphore` in a compute kernel.**
- **A caller `GlobalSemaphore` that no override re-applies on a cache hit.**
- **`*FusedOpSignaler`**: fused matmul+CCL ops read runtime args across ops by position. The Metal 2.0 matmul forks reject a fused op on purpose.
- **`GlobalCircularBuffer`**, already gated.
