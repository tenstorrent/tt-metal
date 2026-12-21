# SPDX-FileCopyrightText: 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Cap'N Proto file schema: https://capnproto.org/language.html

@0xf8b5d6e3c2a19074;

using Cxx = import "/capnp/c++.capnp";
$Cxx.namespace("tt::tt_metal::inspector::rpc");

# Inspector RPC interface for querying TT-Metal runtime state

struct KernelArg {
    name @0 :Text;  # empty if unnamed
    value @1 :UInt32;
}

struct RuntimeArgCount {
    core @0 :LogicalCoord;
    count @1 :UInt32;  # without the watcher count word
}

# Values live in L1 at kernel_config_base + rta_offset.
struct RuntimeArgs {
    names @0 :List(Text);  # names[i] names word i, empty if unnamed; words past the end, like varargs, are unnamed
    counts @1 :List(RuntimeArgCount);  # kernel cores not listed have no args
}

# Values live in L1 at kernel_config_base + crta_offset.
struct CommonRuntimeArgs {
    names @0 :List(Text);  # like RuntimeArgs.names
    count @1 :UInt32;  # the same on every core of the kernel, without the watcher count word
}

struct KernelData {
    watcherKernelId @0 :Int32;
    name @1 :Text;
    path @2 :Text;
    source @3 :Text;
    programId @4 :UInt64;
    processorElfPaths @5 :List(Text);
    compileTimeArgs @6 :List(KernelArg);  # positional, then named
    runtimeArgs @7 :RuntimeArgs;
    commonRuntimeArgs @8 :CommonRuntimeArgs;
}

enum BinaryStatus {
    notSent @0;
    inFlight @1;
    committed @2;
}

struct DeviceBinaryStatus {
    metalDeviceId @0 :UInt64;
    status @1 :BinaryStatus;
}

struct LogicalCoreRange {
    start @0 :LogicalCoord;
    end @1 :LogicalCoord;
}

enum SemaphoreCoreType {
    tensix @0;
    eth @1;
}

struct SemaphoreData {
    id @0 :UInt32;
    coreType @1 :SemaphoreCoreType;
    initialValue @2 :UInt32;
    offset @3 :UInt32;  # bytes from kernel_config_base + sem_offset
    coreRanges @4 :List(LogicalCoreRange);
}

struct ProgramData {
    programId @0 :UInt64;
    compiled @1 :Bool;
    binaryStatusPerDevice @2 :List(DeviceBinaryStatus);
    kernels @3 :List(KernelData);
    semaphores @4 :List(SemaphoreData);
}

# A named kernel arg and its value: a compile-time arg, a common runtime arg, or a runtime arg on some cores.
# A runtime arg's value is the one from the last launch.
struct NamedKernelArg {
    name @0 :Text;
    value @1 :UInt32;
    cores @2 :List(LogicalCoord);  # the cores a runtime arg has this value on; empty: all of the kernel's cores
}

struct KernelNamedArgs {
    coreRanges @0 :List(LogicalCoreRange);  # the kernel's cores
    args @1 :List(NamedKernelArg);
}

# The named kernel args of a program ttnn launched and when it last launched it.
struct ProgramNamedArgs {
    runtimeId @0 :UInt64;  # its last launch, as MeshWorkloadRuntimeEntry.runtimeId
    tensorsRecorded @1 :UInt64;  # at its last launch: how many tensors were recorded by then
    meshId @2 :Int32;  # the MeshDevice of its last launch, as TensorRecord.meshId; -1 if not known
    kernels @3 :List(KernelNamedArgs);
}

struct GlobalSemaphoreRecord {
    address @0 :UInt64;
    coreRanges @1 :List(LogicalCoreRange);
    chipIds @2 :List(UInt32);  # metal device ids this rank owns
    resetValue @3 :Int64;  # last value the host wrote (initial value or reset), -1 if none
}

# Pages of a tensor that are contiguous on one core.
# Page i is at address + i * alignedPageSize and is tensor page hostPageStart + i * hostPageStride.
struct TensorRegion {
    coreX @0 :UInt32;  # logical for L1; DRAM: the bank's endpoint for NOC0, in NOC0 coordinates
    coreY @1 :UInt32;
    isDram @2 :Bool;
    address @3 :UInt64;  # of the first page, bank offset included
    hostPageStart @4 :UInt32;
    numPages @5 :UInt32;
    hostPageStride @6 :UInt32;
    hasShardCore @7 :Bool;
    shardCore @8 :LogicalCoord;  # core that owns the shard; for DRAM, (bank, 0)
    noc1CoreX @9 :UInt32;  # DRAM: the bank's endpoint for NOC1, in NOC0 coordinates
    noc1CoreY @10 :UInt32;
    devicePage @11 :UInt32;  # sharded: position of the first page among its core's pages
}

struct TensorChipRegions {
    chipId @0 :UInt32;
    regions @1 :List(TensorRegion);
}

struct TensorRecord {
    tensorId @0 :UInt64;  # ttnn's tensor id when the tensor was made (tensor.tensor_id in Python, unless given a new one)
    address @1 :UInt64;  # MeshBuffer address; 0 for a per-core allocated tensor (each core's is in the regions)
    dataType @2 :Text;  # e.g. BFLOAT16
    layout @3 :Text;  # ROW_MAJOR or TILE
    bufferType @4 :Text;  # DRAM, L1 or L1_SMALL
    memoryLayout @5 :Text;  # e.g. HEIGHT_SHARDED
    logicalShape @6 :List(UInt32);
    paddedShape @7 :List(UInt32);
    physicalShape @8 :List(UInt32);  # [height, width] the pages cover
    tileShape @9 :List(UInt32);
    faceShape @10 :List(UInt32);
    transposeWithinFace @11 :Bool;  # tile flags; false for ROW_MAJOR
    transposeOfFaces @12 :Bool;
    pageSize @13 :UInt64;  # bytes of data in a page
    alignedPageSize @14 :UInt64;  # bytes between pages
    numPages @15 :UInt32;  # per device
    shardShapeInPages @16 :List(UInt32);  # N-D, not squeezed; empty if not sharded or not known
    chipIds @17 :List(UInt32);  # metal device ids on this rank that hold it
    regions @18 :List(TensorRegion);  # when the same on every device
    chipRegions @19 :List(TensorChipRegions);  # otherwise, one entry per device
    meshId @20 :Int32;  # the MeshDevice it was made on
    # The first tensor recorded in the memory it was made in, if another one: it is a view of that tensor, as a reshape
    # of an op's result is. All ones if none.
    viewOf @21 :UInt64 = 0xffffffffffffffff;
    # 0 for the first tensor recorded, then 1, 2, ...: one with a number >= an op's tensorsRecorded was made after it.
    recordNumber @22 :UInt64;
}

struct MeshDeviceData {
    meshId @0 :Int64;
    devices @1 :List(UInt32);
    shape @2 :List(UInt32);
    parentMeshId @3 :Int64;  # -1 if no parent
    initialized @4 :Bool;
    programCacheEnabled @5 :Bool;
}

struct MeshSocketCore {
    fabricChipId @0 :UInt32;
    coreX @1 :UInt32;
    coreY @2 :UInt32;
}

struct MeshSocketLocalCore {
    core @0 :MeshSocketCore;
    chipId @1 :UInt32;            # metal device id, resolvable only for cores this rank owns
    peers @2 :List(MeshSocketCore);  # more than one when a sender core feeds several downstreams
}

struct MeshSocketRecord {
    isSender @0 :Bool;
    configBufferAddress @1 :UInt64;
    dataBufferAddress @2 :UInt64;
    localCores @3 :List(MeshSocketLocalCore);  # only the cores this rank owns
    fifoSize @4 :UInt64;
    bytesAckedOffsetBytes @5 :UInt32;  # config_addr + this = bytes_acked_array[0]
    bytesAckedStrideBytes @6 :UInt32;
    # One mesh id per side, so these are per socket, not per core.
    localMeshId @7 :UInt32;       # cross-rank stitch key for this side
    peerMeshId @8 :UInt32;        # matches the peer rank's localMeshId
    # D2H/H2D: the peer is the host, so localCores have no peers and peerMeshId is left at 0.
    peerIsHost @9 :Bool;
}

struct OperationTensorRecord {
    tensorId @0 :UInt64;  # as in TensorRecord; its current id if it is not recorded, like a host tensor
    isOutput @1 :Bool;
    position @2 :UInt32;  # among the inputs, or outputs; an input that is also an output is left out but counted
}

struct MeshWorkloadRuntimeEntry {
    workloadId @0 :UInt64;
    runtimeId @1 :UInt64;
    operationName @2 :Text;
    operationParameters @3 :Text;
    traceId @4 :UInt32 = 0xFFFFFFFF;
    tensors @5 :List(OperationTensorRecord);  # inputs, then outputs; empty if not captured
    tensorsRecorded @6 :UInt64;  # at its launch: how many tensors were recorded by then; 0 if not known
}

# Build environment info for a specific device
# Used to get correct firmware path for each device and build config,
# enabling correct firmware path resolution without relying on relative
# paths
struct BuildEnvData {
    buildKey @0 :UInt64; # Unique identifier for the build configuration
    firmwarePath @1 :Text; # Absolute path to the firmware directory for this device
    fwCompileHash @2 :UInt64; # Hash of the firmware compilation settings
    # Whether DRAM programmable RISC cores are enabled on this device (Blackhole only)
    dramProgrammableCoresEnabled @3 :Bool;
    tensixFwLaunchAddrValue @4 :UInt32; # Expected value at L1[0] for TENSIX worker cores
}

struct BuildEnvPerDevice {
    metalDeviceId @0 :UInt64;
    buildInfo @1 :BuildEnvData;
}

# Per Dispatch Core Information
struct CoreInfo {
    workType @0: Text;
    metalDeviceId @1: Int32;
    servicingMetalDeviceId @2: Int32;
    eventID @3: UInt32;
    cqId @4: UInt8;
}

# Virtual core coordinates are used as a unique key to fetch dispatch/prefetch core information
# Same as tt_cxy_pair
struct VirtualCore {
    chip @0: UInt64;
    x @1: UInt64;
    y @2: UInt64;
}

# Per entry information of a dispatch/dispatch_s/prefetch core
# Contains virtual coordinates and associated information
struct CoreEntry {
  key  @0 :VirtualCore;       # chip,x,y (virtual)
  info @1 :CoreInfo;  # metalDeviceId, servicingMetalDeviceId, workType, cqId
}

# Simplified core type enum for grouping cores by their storage category
# Maps to the three internal data structures: dispatch_core_info,
# dispatch_s_core_info, prefetch_core_info
enum CoreCategory {
    prefetch @0;
    dispatch @1;
    dispatchS @2;
    count @3; # Sentinel value representing the total count of CoreCategory enum values
}

# Struct to group core entries by category
struct CoreEntriesByCategory {
    category @0 :CoreCategory;
    entries @1 :List(CoreEntry);
}

# Mapping from logical metal ID to unique ID
struct MetalDeviceIdToUniqueId {
    metalDeviceId @0 :UInt64;
    uniqueId @1 :UInt64;
}

# Logical (x, y) coordinate without chip - chip is the map key
struct LogicalCoord {
    x @0 :UInt64;
    y @1 :UInt64;
}

# Translated/virtual (UMD) (x, y) coordinate without chip - chip is the map key. A distinct type from
# LogicalCoord so the coordinate system is explicit at the schema level; translated coords are used
# where logical coords would be ambiguous between UMD and Metal (e.g. DRAM subchannel numbering).
struct TranslatedCoord {
    x @0 :UInt64;
    y @1 :UInt64;
}

# Per-chip: block type -> list of logical coordinates
struct BlocksByTypePerChip {
    activeEth @0 :List(LogicalCoord);
    idleEth @1 :List(LogicalCoord);
}

# One entry per chip: chipId -> blocks by type
struct ChipBlocksByType {
    chipId @0 :UInt64;
    blocks @1 :BlocksByTypePerChip;
    # The DRAM cores Metal manages, i.e. every DRAM endpoint EXCEPT each view's NOC0 worker endpoint.
    # The excluded NOC0 endpoints carry regular NOC0 DRAM traffic and are owned by the syseng firmware
    # (CMFW DRAM telemetry, SYS-1419); Metal runs no DRISC firmware there, so tools should dump only
    # the cores in this list. Reported as TranslatedCoord so consumers resolve cores without the
    # UMD-vs-metal logical-DRAM numbering mismatch.
    dramCores @2 :List(TranslatedCoord);
}

enum ConfigurationScope {
    environment @0;
    rtOptions @1;
    ttnnConfig @2;
}

struct ConfigurationEntry {
    name @0 :Text;
    value @1 :Text;
    scope @2 :ConfigurationScope;
}

struct MappedDevice {
    isLocal @0 :Bool;
    localChipId @1 :UInt32;   # valid iff isLocal
    fabricMeshId @2 :UInt32;  # global identity (always valid)
    fabricChipId @3 :UInt32;
}

struct SystemMeshData {
    globalShape @0 :List(UInt32);          # Global mesh shape across all hosts
    localShape @1 :List(UInt32);           # This host's local mesh shape
    localOffset @2 :List(UInt32);          # Where this host's slice sits in the global mesh
    mappedDevices @3 :List(MappedDevice);  # Row-major over globalShape
}

interface Inspector {
    # Get programs currently alive
    getPrograms @0 () -> (programs :List(ProgramData));

    # Get mesh devices currently alive
    getMeshDevices @1 () -> (meshDevices :List(MeshDeviceData));

    # Get list of local devices that are being used by this Metal runtime
    getDevicesInUse @2 () -> (metalDeviceIds :List(UInt64));

    # Search for a kernel
    getKernel @3 (watcherKernelId :Int32) -> (kernel :KernelData);

    # Get build environment information for all devices
    # Returns device-specific firmware paths and build configuration.
    # This replaces the old approach of constructing relative paths,
    # providing correct firmware locations for each device
    getAllBuildEnvs @4 () -> (buildEnvs :List(BuildEnvPerDevice));

    # Get all core Info
    getAllDispatchCoreInfos @5 () -> (coresByCategory :List(CoreEntriesByCategory));

    # Get mapping from metal device ID to unique ID for all devices
    getMetalDeviceIdMappings @6 () -> (mappings :List(MetalDeviceIdToUniqueId));

    # Get runtime entries for mesh workloads
    getMeshWorkloadRuntimeEntries @7 () -> (runtimeEntries :List(MeshWorkloadRuntimeEntry));

    # Chip -> block type -> list of logical (x,y). One entry per chip.
    getBlocksByType @8 () -> (chips :List(ChipBlocksByType));

    # Get configuration data (environment variables, runtime options, TTNN config)
    getConfiguration @9 () -> (entries :List(ConfigurationEntry));

    # Get the host's SystemMesh shape (global + local).
    getSystemMesh @10 () -> (systemMesh :SystemMeshData);

    # Get MeshSockets created during this run (config buffer address + graph edges).
    getSockets @11 () -> (sockets :List(MeshSocketRecord));

    # Get GlobalSemaphores currently alive.
    getGlobalSemaphores @12 () -> (semaphores :List(GlobalSemaphoreRecord));

    # Get the device tensors that exist and whose memory is allocated, with where their pages are.
    getTensors @13 () -> (tensors :List(TensorRecord));

    # Get the named kernel args of the programs ttnn launched, with their values, for naming tensors.
    getProgramNamedArgs @14 () -> (programs :List(ProgramNamedArgs));
}
