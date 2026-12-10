export interface DecodedFile {
    header: DecodedFileHeader;
    field_categories: Record<FieldsOwner, Record<string, FieldCategory>>;
    manifest: ManifestFacts;
    decoded: DecodedRankData;
}

export interface DecodedFileHeader {
    decoded_version: number;
    file_kind: string;
    manifest_version: number;
    inputs: DecodeInputFiles;
    capture: CaptureMetadata;
    decode: DecodeIdentity;
    coverage: RankCoverage;
}

export interface DecodeInputFiles {
    manifest: FileDigest;
    capture_record: FileDigest;
    bin: FileDigest;
}

export interface FileDigest {
    file: string;
    size_bytes: number;
    blake3: string;
}

export interface CaptureMetadata {
    capture_id: string;
    git_sha: string;
    cluster_id: string | null;
    started_at: string;
    finished_at: string;
    rounds: RoundOptions;
    discovery_skipped_cores: DiscoverySkippedCore[];
}

export interface RoundOptions {
    num_rounds: number;
    interval_ms: number;
}

export interface DiscoverySkippedCore {
    asic_id: string;
    core: CoreCoordinates;
    reason: string;
}

export interface CoreCoordinates {
    x: number;
    y: number;
}

export interface DecodeIdentity {
    git_sha: string;
    git_dirty: boolean;
    version: string;
    build_type: string;
    decoded_at: string;
}

export interface RankCoverage {
    num_routers: number;
    num_routers_complete: number;
    num_routers_partial: number;
    num_routers_not_read: number;
    num_regions: number;
    num_regions_unread: number;
}

export type FieldsOwner = "router" | "sender_channel" | "receiver_channel" | "downstream_edge";

export type FieldCategory = "lifecycle" | "kernel_params" | "flow_control" | "control_info" | "diagnostics";

export interface ManifestFacts {
    run: RunInfo;
    fabric: FabricInfo;
    arch: Arch;
    meshes: Mesh[];
}

export interface RunInfo {
    run_id: string;
    mpi_rank: number;
    world_size: number;
    subcontext: Subcontext | null;
    host_name: string;
    written_at: string;
    build: BuildIdentity;
}

export interface Subcontext {
    id: number;
    rank: number;
    size: number;
}

export interface BuildIdentity {
    git_sha: string;
    git_sha_short: string;
    version: string;
    build_type: string;
    git_dirty: boolean;
}

export interface FabricInfo {
    config: FabricSettings;
    topology: Topology;
    is_2d_routing: boolean;
    packet_header: string;
    packet_header_size_bytes: number;
    max_payload_size_bytes: number;
    channel_buffer_size_bytes: number;
    routing_2d_route_buffer_size: number | null;
    routing_1d_extension_words: number | null;
    multi_txq: boolean;
    host_clears: HostClear[];
    intermesh_vc: IntermeshVc;
}

export interface FabricSettings {
    fabric_config: FabricConfig;
    reliability_mode: FabricReliabilityMode;
    num_routing_planes: number | null;
    tensix_config: FabricTensixConfig;
    udm_mode: FabricUDMMode;
    fabric_manager: FabricManagerMode;
    router_config: FabricRouterConfig;
}

export type FabricConfig = "disabled" | "fabric_1d_neighbor_exchange" | "fabric_1d" | "fabric_1d_ring" | "fabric_2d" | "fabric_2d_torus_x" | "fabric_2d_torus_y" | "fabric_2d_torus_xy" | "custom" | "mgd_default";

export type FabricReliabilityMode = "strict_system_health_setup_mode" | "relaxed_system_health_setup_mode" | "dynamic_reconfiguration_setup_mode";

export type FabricTensixConfig = "disabled" | "mux" | "udm";

export type FabricUDMMode = "disabled" | "enabled";

export type FabricManagerMode = "enabled" | "init_fabric" | "terminate_fabric" | "default";

export interface FabricRouterConfig {
    max_packet_payload_size_bytes: number | null;
}

export type Topology = "neighborexchange" | "linear" | "ring" | "mesh" | "torus";

export interface HostClear {
    address: number;
    size_bytes: number;
}

export interface IntermeshVc {
    mode: IntermeshVCMode;
    requires_vc1: boolean;
    requires_vc2: boolean;
    intermesh_vc_disabled: boolean;
}

export type IntermeshVCMode = "disabled" | "edge_only" | "full_mesh" | "full_mesh_with_pass_through";

export interface Arch {
    name: ARCH;
    l1: EthCoreL1;
    l1_areas: ArchAreas;
    heartbeat_protocol: HeartbeatProtocol;
    core_registers: CoreRegisters;
    fabric_telemetry_version: number;
    noc_address: NocAddressLayout;
}

export type ARCH = "wormhole_b0" | "blackhole" | "quasar" | "invalid";

export interface EthCoreL1 {
    address: number;
    size_bytes: number;
}

export interface ArchAreas {
    heartbeat: L1;
    fabric_telemetry: L1;
    routing_table: L1;
    eth_fw_mailbox: L1 | null;
    base_fw_port_status: L1 | null;
    base_fw_train_status: L1 | null;
    base_fw_retrain_count: L1 | null;
    base_fw_rx_link_up: L1 | null;
    base_fw_postcode: L1 | null;
}

export interface L1 {
    address: number;
    num_elements: number;
    element_size: number;
    type: string;
    multi_sampled: MultiSampleRole | null;
    active: boolean;
}

export type MultiSampleRole = "loop_heartbeat" | "fabric_telemetry";

export interface HeartbeatProtocol {
    magic: number;
    magic_mask: number;
    period_iters: number;
}

export interface CoreRegisters {
    soft_reset: SoftResetRegister;
    wall_clock_low: CoreRegister;
    wall_clock_high: CoreRegister;
}

export interface SoftResetRegister {
    address: number;
    reset_masks: number[];
}

export interface CoreRegister {
    address: number;
}

export interface NocAddressLayout {
    local_bits: number;
    node_id_bits: number;
}

export interface Mesh {
    mesh_id: number;
    shape: number[];
    torus: MeshTorus;
    express_routing: boolean;
    express_axis: Fabric2DAxis | null;
    credit_transport: VcCreditTransport[] | null;
    chips: Chip[];
}

export interface MeshTorus {
    y: boolean;
    x: boolean;
}

export type Fabric2DAxis = "y" | "x";

export interface VcCreditTransport {
    vc: number;
    backing: CreditBacking;
}

export type CreditBacking = "stream_register" | "l1_counter";

export interface Chip {
    chip_id: number;
    mesh_coord: number[];
    host_rank: number | null;
    local: LocalChip | null;
}

export interface LocalChip {
    physical_chip_id: number;
    asic_id: string;
    z_port_role: ZPortRole;
    local_sync: LocalSync | null;
    routers: Router[];
}

export type ZPortRole = "none" | "intermesh_boundary" | "express_chord";

export interface LocalSync {
    master: string;
    num_routers: number;
    router_channels_mask: number;
}

export interface Router {
    key: RouterKey;
    placement: RouterPlacement;
    link: EthLink;
    shape: RouterStructure;
    credit_counters: Record<CreditCounterArray, L1>;
    channels: RouterChannels;
    intra_chip_downstream_edges: DownstreamEdge[][];
    live_downstreams: Record<DownstreamArrayVc, EthChanDirections[]> | null;
    fields: RouterFields[];
    eriscs: Erisc[];
    leftover_l1: L1 | null;
}

export interface RouterKey {
    direction: EthChanDirections;
    routing_plane: number;
}

export type EthChanDirections = "east" | "west" | "north" | "south" | "z" | "count";

export interface RouterPlacement {
    eth_chan: number;
    logical_core: CoreCoordinates;
    virtual_core: CoreCoordinates;
}

export interface EthLink {
    edge_capability: EdgeCapability;
    peer: string | null;
    cross_host: boolean;
    wrap: boolean;
    dispatch_link: boolean;
}

export type EdgeCapability = "intramesh_cardinal" | "intramesh_express" | "intermesh" | "interdomain" | "intradomain";

export interface RouterStructure {
    num_active_eriscs: number;
    channel_trimming_overrides_applied: boolean;
    has_tensix_extension: boolean;
}

export type CreditCounterArray = "to_sender_ack" | "to_sender_completion" | "receiver_ack" | "receiver_completion";

export interface RouterChannels {
    senders: SenderChannel[][];
    receivers: ReceiverChannel[][];
}

export interface SenderChannel {
    status: ChannelStatus;
    serviced_by_eriscs: number[];
    producer: "worker" | "tensix_mux" | { kind: "sibling_router"; router: string; } | null;
    ring_buffer: L1 | null;
    fields: SenderChannelFields[];
}

export type ChannelStatus = "active" | "vc_not_serviced" | "mux" | "trimmed";

export interface SenderChannelFields {
    first_level_ack: boolean;
    is_injection_channel: boolean;
    injection_min_free_slots: number | null;
    free_slots: StreamReg | null;
    producer_credit_return_noc: number;
    producer_credit_return_cmd_buf: NocCmdBuf;
    connection: L1 | null;
    conn_info: L1 | null;
    buffer_index_sem: L1 | null;
    static_connection: boolean;
    live_check_skip: boolean;
}

export interface StreamReg {
    stream_id: number;
    address: number;
    role: StreamRole | ScratchRole;
    read_mask: number;
    type: string;
    multi_sampled: MultiSampleRole | null;
    active: boolean;
}

export type StreamRole = "receiver_pkts_sent" | "sender_pkts_acked" | "sender_pkts_completed" | "downstream_free_slots" | "sender_free_slots" | "vc2_sender_free_slots" | "vc2_receiver_free_slots" | "tensix_relay_free_slots";

export type ScratchRole = "multi_risc_teardown_sync" | "eth_retrain_link_sync";

export type NocCmdBuf = "wr_cmd_buf" | "rd_cmd_buf" | "wr_reg_cmd_buf" | "at_cmd_buf";

export interface ReceiverChannel {
    status: ChannelStatus;
    serviced_by_eriscs: number[];
    forwards_on_vc: (number | null)[];
    ring_buffer: L1 | null;
    peer_receiver_slots: PeerReceiverSlots[];
    fields: ReceiverChannelFields[];
}

export interface PeerReceiverSlots {
    base_address: number;
    num_slots: number;
}

export interface ReceiverChannelFields {
    forwarding_disabled: boolean;
    intermesh_ingress: boolean | null;
    forward_noc: number;
    forward_data_cmd_buf: NocCmdBuf;
    forward_sync_cmd_buf: NocCmdBuf;
    downstream_sender_num_slots: number;
    local_write_noc: number;
    local_write_cmd_buf: NocCmdBuf;
    pkts_sent: StreamReg | null;
    completion_group_size: number;
    num_trids: number;
    trid_start: number;
}

export interface DownstreamEdge {
    number: number;
    downstream_channel: string;
    through_tensix_mux: boolean;
    fields: DownstreamEdgeFields[];
}

export interface DownstreamEdgeFields {
    free_slots: StreamReg | null;
    teardown_sem: L1 | null;
    landing_ring_buffer_base: number;
    landing_noc_x: number;
    landing_noc_y: number;
    landing_connection: number;
    landing_conn_info: number;
}

export type DownstreamArrayVc = "vc0" | "vc1";

export interface RouterFields {
    edm_status: L1 | null;
    termination_signal: L1 | null;
    local_sync: L1 | null;
    local_tensix_sync: L1 | null;
    handshake: L1 | null;
    handshake_sender: boolean;
    erisc_sync: StreamReg | null;
    retrain_sync: StreamReg | null;
    notify_worker_src: L1 | null;
    my_direction: EthChanDirections;
    wait_for_host_signal: boolean;
    idle_context_switching: boolean;
    context_switch_interval: number;
    handshake_context_switch_timeout: number;
    txq_spin_wait_completion_ack: boolean;
    txq_accept_ahead: number;
    txq_seq_update_timeout: number;
    risc_cpu_data_cache: boolean;
    vc0_bubble_flow_control: boolean;
    speedy_vc0: boolean;
    forward_noc_vc: number;
    local_write_noc_vc: number;
    all_paths_use_same_noc: boolean;
    perf_telemetry: L1 | null;
    code_profiling: L1 | null;
    channel_trimming_capture_enabled: boolean;
    channel_trimming_capture: L1 | null;
    channel_progress_log_enabled: boolean;
    channel_progress_log: L1 | null;
    local_handshake_master: boolean;
    handshake_enabled: boolean;
    context_switch_enabled: boolean;
    opens_vc0_downstream_connections: boolean;
    opens_vc1_downstream_connections: boolean;
    teardown_check_iterations: number;
    telemetry_stats_mask: number;
    telemetry_enabled: boolean;
    perf_telemetry_mode: number;
    code_profiling_timers: number;
    sender_txq: number;
    receiver_txq: number;
    intermesh_router: boolean;
    intermesh_edge: boolean;
    intramesh_edge: boolean;
    vc0_downstream_edm_size: number;
    vc1_downstream_edm_size: number;
    mesh_x_size: number | null;
    mesh_y_size: number | null;
}

export interface Erisc {
    processor: DataMovementProcessor;
    physical_erisc: number;
    opt_level: KernelBuildOptLevel;
}

export type DataMovementProcessor = "riscv_0" | "riscv_1" | "riscv_2" | "riscv_3" | "riscv_4" | "riscv_5" | "riscv_6" | "riscv_7";

export type KernelBuildOptLevel = "o1" | "o2" | "o3" | "o0" | "os" | "ofast" | "oz";

export interface DecodedRankData {
    findings: FindingRecord[];
    chips: Record<string, ChipAnalysis>;
    routers: Record<string, DecodedRouterData>;
}

export interface FindingRecord {
    code: FindingCode;
    severity: FindingSeverity;
    origin: FindingOrigin;
    paths: string[];
    message: string;
}

export type FindingCode = "router_not_read" | "l1_read_failed" | "register_read_failed" | "round_read_failed" | "core_mismatch" | "router_not_in_manifest" | "register_not_captured" | "outside_captured_l1" | "type_larger_than_element" | "unknown_enumerator" | "stream_count_out_of_range" | "uncredited_at_peer_negative" | "slot_counts_over_depth" | "progress_log_next_slot_outside_ring" | "connected_not_live" | "live_not_connected" | "routing_table_copies_differ" | "routing_table_identity_mismatch" | "routing_table_shape_mismatch" | "routing_table_shape_invalid" | "routing_table_mesh_members_differ";

export type FindingSeverity = "error" | "warning" | "info";

export type FindingOrigin = "capture" | "decode";

export interface ChipAnalysis {
    routing: ChipRoutingAnalysis;
}

export interface ChipRoutingAnalysis {
    copies: RoutingTableCopyAnalysis[];
}

export interface RoutingTableCopyAnalysis {
    routers: string[];
    read_router: string;
    at: number;
    table: ChipRoutingTable;
}

export interface ChipRoutingTable {
    identity: ChipRoutingIdentity;
    intra_mesh_directions: (EthChanDirections | EthChanMagicValues | null)[];
    inter_mesh_directions: Record<string, EthChanDirections | EthChanMagicValues | null>;
    mode: { kind: "routing_table1d"; path_table: PathTable1d | null; } | { kind: "routing_table2d"; exit_nodes: Record<string, number>; action_vectors: ActionVectors2d | null; multicast_trees: McastTrees2d | null; };
}

export interface ChipRoutingIdentity {
    mesh_id: number;
    device_id: number;
    mesh_coord: number[];
    mesh_shape: number[];
}

export type EthChanMagicValues = "invalid_direction" | "invalid_routing_table_entry";

export interface PathTable1d {
    entries: PathTable1dEntry[];
    num_zero_entries: number;
}

export interface PathTable1dEntry {
    index: number;
    hops: number;
    actions: HopAction[];
}

export type HopAction = "noop" | "write_only" | "forward_only" | "write_and_forward";

export interface ActionVectors2d {
    y: AxisCode2d[][];
    x: AxisCode2d[][];
}

export type AxisCode2d = "stop" | "east" | "west" | "north" | "south" | "z";

export interface McastTrees2d {
    y: McastTreeEdge[];
    x: McastTreeEdge[];
}

export interface McastTreeEdge {
    child: number;
    parent: number;
    direction: AxisCode2d;
}

export interface DecodedRouterData {
    regions: Record<string, { kind: "decoded_active"; full: DecodedRead | null; rounds: DecodedRoundRead[] | null; } | { kind: "decoded_inactive_l1"; at: number; bytes: ByteCounts; } | { kind: "decoded_inactive_reg"; at: number; raw: number; } | { kind: "decoded_unread"; reason: UnreadCode; }>;
    arch_areas: Record<string, { kind: "decoded_active"; full: DecodedRead | null; rounds: DecodedRoundRead[] | null; } | { kind: "decoded_inactive_l1"; at: number; bytes: ByteCounts; } | { kind: "decoded_inactive_reg"; at: number; raw: number; } | { kind: "decoded_unread"; reason: UnreadCode; }>;
    analysis: RouterAnalysis;
    sender_channel_analyses: SenderChannelAnalysis[][];
    receiver_channel_analyses: ReceiverChannelAnalysis[][];
    handshakes: EriscHandshake[];
    code_profiling_timers: EriscCodeProfilingTimers[];
    telemetry: TelemetryAnalysis;
    header_slots: Record<string, HeaderSlotsAnalysis>;
}

export interface DecodedRead {
    at: number;
    t_ns: number;
    value: { kind: "l1_elements"; elements: (number | string | TerminationSignal | ConnectionValue | CoordinatedEriscContextSwitchState | { kind: "handshake_info_view"; local_value: number; neighbor_mesh_id: number; neighbor_device_id: number; padding0: number; padding: number[]; scratch: number[]; } | { kind: "sender_channel_producer_cursor"; write_counter: number; write_index: number; align_pad_0: number; align_pad_1: number; } | { kind: "edm_channel_worker_location_info"; worker_semaphore_address: number; align_pad_0: number; align_pad_1: number; align_pad_2: number; worker_teardown_semaphore_address: number; align_pad_3: number; align_pad_4: number; align_pad_5: number; worker_xy: WorkerCoordinates; align_pad_6: number; align_pad_7: number; align_pad_8: number; edm_read_counter: number; align_pad_9: number; align_pad_10: number; align_pad_11: number; } | { kind: "fabric_datapath_usage_l1_results"; sender_channel_min_packet_size_seen_bytes_by_vc: number[]; sender_channel_max_packet_size_seen_bytes_by_vc: number[]; sender_channel_used_bitfield_by_vc: number; sender_channel_forwarded_to_bitfield_by_vc: number[]; receiver_channel_data_forwarded_bitfield_by_vc: number; used_noc_send_type_by_vc_bitfield: number[]; } | { kind: "channel_progress_log"; sender_channels: SenderChannelProgressRecord[]; receiver_channels: ReceiverChannelProgressRecord[]; sender_pov_receiver_free_slots_per_vc: number[]; receiver_pov_sender_next_slot_addr_by_vc: number[][]; relay_next_slot_addr: number; } | { kind: "code_profiling_timer_view"; timer: CodeProfilingTimerType | null; total_cycles: number; num_instances: number; } | { kind: "fabric_telemetry_view"; static_info: StaticInfo; dynamic_info: DynamicInfoView; postcode: string; scratch: number[]; } | { kind: "other_fabric_telemetry_version"; version: number; raw: number[]; } | { kind: "router_state_view"; state: RouterState; command: RouterCommand; } | { kind: "packet_header_view"; noc_send_type: NocSendType; payload_size_bytes: number; src_ch_id: number; command: { kind: "unicast_command"; noc: NocAddress; } | { kind: "unicast_inline_write_command"; noc: NocAddress; value: number; } | { kind: "unicast_atomic_inc_command"; noc: NocAddress; increment: number; flush: boolean; } | { kind: "fused_unicast_atomic_inc_command"; noc: NocAddress; semaphore_noc: NocAddress; increment: number; flush: boolean; } | { kind: "scatter_write_command"; chunks: ({ kind: "scatter_write_chunk"; noc: NocAddress; size_bytes: number | null; } | { kind: "scatter_sem_inc_chunk"; noc: NocAddress; increment: number | null; } | { kind: "scatter_nop_chunk"; noc: NocAddress; })[]; last_chunk: NocScatterWriteChunkEncoding | null; } | { kind: "sparse_multicast_write_command"; writes: NocAddress[][]; } | { kind: "multicast_write_command"; rect: NocMulticastRect; } | { kind: "multicast_atomic_inc_command"; rect: NocMulticastRect; increment: number; } | null; route: { kind: "route1d"; actions: HopAction[]; } | { kind: "route2d"; y: ActionBit[][]; x: ActionBit[][]; dst: string; mcast: McastHops | null; }; })[]; } | { kind: "byte_counts"; size_bytes: number; nonzero_bytes: number; } | { kind: "stream_count"; raw: number | null; count: number; signed_count: number | null; depth: number | null; detail: { kind: "sender_free_slots_detail"; unsent: number | null; } | { kind: "downstream_free_slots_detail"; uncredited: number | null; } | { kind: "receiver_pkts_sent_detail"; credit_mode: CreditMode | null; } | "plain_stream_count_detail"; } | { kind: "erisc_sync"; raw: number | null; value: number; phase: EriscSyncPhase | null; step: string | null; } | { kind: "stream_value"; raw: number | null; value: number | string | TerminationSignal | ConnectionValue | CoordinatedEriscContextSwitchState | { kind: "handshake_info_view"; local_value: number; neighbor_mesh_id: number; neighbor_device_id: number; padding0: number; padding: number[]; scratch: number[]; } | { kind: "sender_channel_producer_cursor"; write_counter: number; write_index: number; align_pad_0: number; align_pad_1: number; } | { kind: "edm_channel_worker_location_info"; worker_semaphore_address: number; align_pad_0: number; align_pad_1: number; align_pad_2: number; worker_teardown_semaphore_address: number; align_pad_3: number; align_pad_4: number; align_pad_5: number; worker_xy: WorkerCoordinates; align_pad_6: number; align_pad_7: number; align_pad_8: number; edm_read_counter: number; align_pad_9: number; align_pad_10: number; align_pad_11: number; } | { kind: "fabric_datapath_usage_l1_results"; sender_channel_min_packet_size_seen_bytes_by_vc: number[]; sender_channel_max_packet_size_seen_bytes_by_vc: number[]; sender_channel_used_bitfield_by_vc: number; sender_channel_forwarded_to_bitfield_by_vc: number[]; receiver_channel_data_forwarded_bitfield_by_vc: number; used_noc_send_type_by_vc_bitfield: number[]; } | { kind: "channel_progress_log"; sender_channels: SenderChannelProgressRecord[]; receiver_channels: ReceiverChannelProgressRecord[]; sender_pov_receiver_free_slots_per_vc: number[]; receiver_pov_sender_next_slot_addr_by_vc: number[][]; relay_next_slot_addr: number; } | { kind: "code_profiling_timer_view"; timer: CodeProfilingTimerType | null; total_cycles: number; num_instances: number; } | { kind: "fabric_telemetry_view"; static_info: StaticInfo; dynamic_info: DynamicInfoView; postcode: string; scratch: number[]; } | { kind: "other_fabric_telemetry_version"; version: number; raw: number[]; } | { kind: "router_state_view"; state: RouterState; command: RouterCommand; } | { kind: "packet_header_view"; noc_send_type: NocSendType; payload_size_bytes: number; src_ch_id: number; command: { kind: "unicast_command"; noc: NocAddress; } | { kind: "unicast_inline_write_command"; noc: NocAddress; value: number; } | { kind: "unicast_atomic_inc_command"; noc: NocAddress; increment: number; flush: boolean; } | { kind: "fused_unicast_atomic_inc_command"; noc: NocAddress; semaphore_noc: NocAddress; increment: number; flush: boolean; } | { kind: "scatter_write_command"; chunks: ({ kind: "scatter_write_chunk"; noc: NocAddress; size_bytes: number | null; } | { kind: "scatter_sem_inc_chunk"; noc: NocAddress; increment: number | null; } | { kind: "scatter_nop_chunk"; noc: NocAddress; })[]; last_chunk: NocScatterWriteChunkEncoding | null; } | { kind: "sparse_multicast_write_command"; writes: NocAddress[][]; } | { kind: "multicast_write_command"; rect: NocMulticastRect; } | { kind: "multicast_atomic_inc_command"; rect: NocMulticastRect; increment: number; } | null; route: { kind: "route1d"; actions: HopAction[]; } | { kind: "route2d"; y: ActionBit[][]; x: ActionBit[][]; dst: string; mcast: McastHops | null; }; }; };
}

export type TerminationSignal = "keep_running" | "gracefully_terminate" | "immediately_terminate";

export type ConnectionValue = "unused_connection_value" | "open_connection_value" | "close_connection_request_value";

export type CoordinatedEriscContextSwitchState = "normal_execution" | "retrain_intent" | "intent_ack" | "retrain_complete" | "complete_ack";

export interface WorkerCoordinates {
    x: number;
    y: number;
}

export interface SenderChannelProgressRecord {
    next_slot_addr: number;
    sent: number;
    completed: number;
    first_level_acked: number;
}

export interface ReceiverChannelProgressRecord {
    next_index: number;
    uncredited: number;
    packets_ready: number;
}

export type CodeProfilingTimerType = "none" | "receiver_channel_forward" | "last";

export interface StaticInfo {
    version: number;
    mesh_id: number;
    neighbor_mesh_id: number;
    device_id: number;
    neighbor_device_id: number;
    direction: number;
    supported_stats: FlagsViewOfDynamicStatistics;
    fabric_config: number;
    channel_in_use: number;
    reserved: number;
}

export interface FlagsViewOfDynamicStatistics {
    value: number;
    names: string[];
    unnamed_bits: number | null;
}

export interface DynamicInfoView {
    tx_bandwidth: BandwidthTelemetry;
    rx_bandwidth: BandwidthTelemetry;
    erisc: EriscDynamicEntry[];
}

export interface BandwidthTelemetry {
    elapsed_active_cycles: number;
    elapsed_cycles: number;
    num_words_sent: number;
    num_packets_sent: number;
}

export interface EriscDynamicEntry {
    router_state: RouterState;
    tx_heartbeat: number;
    rx_heartbeat: number;
}

export type RouterState = "initializing" | "running" | "paused" | "draining" | "retraining";

export type RouterCommand = "run" | "pause" | "drain" | "retrain";

export type NocSendType = "noc_unicast_write" | "noc_unicast_inline_write" | "noc_unicast_atomic_inc" | "noc_fused_unicast_atomic_inc" | "noc_unicast_scatter_write" | "noc_multicast_write" | "noc_multicast_atomic_inc" | "noc_unicast_read" | "noc_sparse_mcast_write";

export interface NocAddress {
    x: number;
    y: number;
    address: number;
}

export type NocScatterWriteChunkEncoding = "chunk_encoding_nop" | "chunk_encoding_unicast_write" | "chunk_encoding_seminc_no_flush" | "chunk_encoding_seminc_flush";

export interface NocMulticastRect {
    address: number;
    start: NocCoordinates;
    size: NocCoordinates;
}

export interface NocCoordinates {
    x: number;
    y: number;
}

export type ActionBit = "action_east" | "action_west" | "action_north" | "action_south" | "action_z" | "action_local_deliver";

export interface McastHops {
    east: number;
    west: number;
    north: number;
    south: number;
}

export type CreditMode = "completion" | "first_level_ack";

export type EriscSyncPhase = "streams_set" | "setup_done" | "handshake_done" | "downstreams_open" | "cmd_bufs_set" | "connected" | "teardown_start" | "transactions_done" | "teardown_done" | "drained" | "peer_connected" | "service_done" | "markers_exchanged";

export interface DecodedRoundRead {
    round: number;
    read: DecodedRead;
}

export interface ByteCounts {
    size_bytes: number;
    nonzero_bytes: number;
}

export type UnreadCode = "not_in_record" | "chip_missing" | "chip_arch_mismatch" | "channel_not_found" | "core_not_found" | "register_read_failed" | "l1_read_failed" | "register_not_captured" | "outside_captured_l1" | "type_larger_than_element";

export interface RouterAnalysis {
    capture: CaptureCoverage;
    activity: RouterActivityVerdict | null;
    directions: VcDirections[] | null;
    routing_table: RouterRoutingTable | null;
}

export interface CaptureCoverage {
    status: RouterReadStatus;
    reason: Unread | null;
    regions: RegionCounts;
}

export type RouterReadStatus = "complete" | "partial" | "not_read";

export interface Unread {
    code: UnreadCode;
    message: string;
}

export interface RegionCounts {
    decoded: number;
    inactive: number;
    unread: number;
}

export interface RouterActivityVerdict {
    loop_heartbeat: LoopHeartbeat;
    telemetry_heartbeats: TelemetryHeartbeat[];
    verdict: RouterActivity;
    stopped: StoppedHeartbeat[];
}

export interface LoopHeartbeat {
    path: string;
    reads: LoopHeartbeatRead[];
    moved: boolean | null;
}

export interface LoopHeartbeatRead {
    round: number | null;
    t_ns: number;
    word: number;
    written_by_router: boolean;
    count: number | null;
}

export interface TelemetryHeartbeat {
    erisc: number;
    side: HeartbeatSide;
    written: boolean;
    reads: TelemetryHeartbeatRead[];
    moved: boolean | null;
}

export type HeartbeatSide = "tx" | "rx";

export interface TelemetryHeartbeatRead {
    round: number | null;
    t_ns: number;
    value: number;
}

export type RouterActivity = "running" | "stuck" | "looping" | "not_looping" | "unknown";

export interface StoppedHeartbeat {
    erisc: number;
    side: HeartbeatSide;
}

export interface VcDirections {
    vc: number;
    connected: EthChanDirections[];
    live: EthChanDirections[];
    connected_not_live: EthChanDirections[];
    live_not_connected: EthChanDirections[];
}

export interface RouterRoutingTable {
    copy: number;
}

export interface SenderChannelAnalysis {
    slots: SenderSlots | null;
    uncredited_at_peer: UncreditedAtPeer | null;
}

export interface SenderSlots {
    record: SenderChannelProgressRecord | null;
    credit_mode: CreditMode;
    free_slots: number | null;
    state: { kind: "slot_ring"; next_slot: number; pending: number; held: number; overlap: number; states: SlotState[][]; } | SlotsUnknownReason;
}

export type SlotState = "free" | "written_not_sent" | "sent_awaiting_credit" | "arrived_not_sent_on" | "sent_on_awaiting_credit";

export type SlotsUnknownReason = "status_unread" | "not_started" | "log_unread" | "register_unread" | "count_out_of_range" | "next_slot_outside_ring";

export interface UncreditedAtPeer {
    value: number;
    producer_edge: string;
    producer_uncredited: number;
    unsent: number;
    read_apart_ns: number;
}

export interface ReceiverChannelAnalysis {
    slots: ReceiverSlots | null;
}

export interface ReceiverSlots {
    record: ReceiverChannelProgressRecord | null;
    credit_mode: CreditMode;
    pkts_sent: number | null;
    state: { kind: "slot_ring"; next_slot: number; pending: number; held: number; overlap: number; states: SlotState[][]; } | SlotsUnknownReason;
}

export interface EriscHandshake {
    erisc: number;
    analysis: HandshakeAnalysis;
}

export interface HandshakeAnalysis {
    complete: boolean;
}

export interface EriscCodeProfilingTimers {
    erisc: number;
    analysis: CodeProfilingTimersAnalysis;
}

export interface CodeProfilingTimersAnalysis {
    enabled: boolean[];
}

export interface TelemetryAnalysis {
    written: TelemetryStatistics;
}

export interface TelemetryStatistics {
    bandwidth: boolean;
    erisc: EriscTelemetryStatistics[];
}

export interface EriscTelemetryStatistics {
    router_state: boolean;
    tx_heartbeat: boolean;
    rx_heartbeat: boolean;
}

export interface HeaderSlotsAnalysis {
    slots: HeaderSlot[];
}

export interface HeaderSlot {
    written: boolean;
    path: ({ kind: "hop"; chip: string; router: string | null; vc: number | null; from: PathLink | null; reads: RouteMap | null; action: HopAction | ActionBit[]; delivers: boolean; end: PathEnd | null; } | { kind: "stop"; chip: string | null; from: PathLink | null; end: PathEnd; })[] | null;
}

export interface PathLink {
    parent: number;
    via: EthChanDirections;
}

export type RouteMap = "y" | "x";

export type PathEnd = "delivered" | "no_action" | "off_mesh" | "unknown_chip" | "loops" | "leaves_mesh";
