// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// Black-box unit tests for the fabric visualizer UI's DecodedFile loader and capture model builder.
// Run with: node --test tests/tt_metal/tt_fabric/fabric_visualizer/ui/test_capture_model.mjs

import assert from "node:assert/strict";
import test from "node:test";

import {
    buildCaptureModel,
    describeDecodedFile,
    fullReadValue,
    liveDirectionsOnVc,
    readFirstL1Struct,
    readL1Elements,
    readStreamCount,
} from "../../../../../tt_metal/fabric/debug/visualizer/ui/js/capture_model.js";
import { CaptureLoadError, loadCapture } from "../../../../../tt_metal/fabric/debug/visualizer/ui/js/load_capture.js";

/**
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").DecodedFile} DecodedFile
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").DiscoverySkippedCore} DiscoverySkippedCore
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").DownstreamEdge} DownstreamEdge
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").FindingRecord} FindingRecord
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").L1} L1
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").LocalChip} LocalChip
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").ReceiverChannel} ReceiverChannel
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").Router} Router
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").RouterActivity} RouterActivity
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").RouterReadStatus} RouterReadStatus
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").RouterVc} RouterVc
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").SenderChannel} SenderChannel
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").StreamReg} StreamReg
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/decoded_types.js").StreamRole} StreamRole
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").CaptureListing} CaptureListing
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").CaptureSource} CaptureSource
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").DecodedActive} DecodedActive
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").DecodedRegion} DecodedRegion
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").LoadedCapture} LoadedCapture
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").ReadValue} ReadValue
 * @typedef {import("../../../../../tt_metal/fabric/debug/visualizer/ui/js/model_types.js").RunListing} RunListing
 */

/**
 * @param {number} address
 * @param {number} [numElements]
 * @param {number} [elementSize]
 * @param {string} [type]
 * @param {boolean} [active]
 * @returns {L1}
 */
function makeL1Def(address, numElements = 1, elementSize = 4, type = "uint32_t", active = true) {
    return { address, num_elements: numElements, element_size: elementSize, type, active, multi_sampled: null };
}

/**
 * @param {number} streamId
 * @param {StreamRole} role
 * @param {boolean} [active]
 * @returns {StreamReg}
 */
function makeStreamRegDef(streamId, role, active = true) {
    return {
        stream_id: streamId,
        address: 0xffb40000 + streamId * 0x1000,
        read_mask: 0xffff,
        role,
        type: "uint32_t",
        multi_sampled: null,
        active,
    };
}

/**
 * @param {ReadValue} value
 * @param {number} [at]
 * @param {number} [tNs]
 * @returns {DecodedActive}
 */
function makeActiveRead(value, at = 0x100, tNs = 1000) {
    return { kind: "decoded_active", full: { at, t_ns: tNs, value }, rounds: null };
}

/**
 * @param {{
 *   direction: Exclude<EthChanDirections, "count">;
 *   routingPlane?: number;
 *   ethChan?: number;
 *   peerPath?: string | null;
 *   crossHost?: boolean;
 *   withChannels?: boolean;
 *   liveDownstreams?: (EthChanDirections[] | null)[] | null;
 * }} options
 * @returns {Router}
 */
function makeRouterManifest({
    direction,
    routingPlane = 0,
    ethChan = 0,
    peerPath = null,
    crossHost = false,
    withChannels = true,
    liveDownstreams = [["east"], []],
}) {
    /** @type {SenderChannel[]} */
    const vc0Senders = [
        {
            status: "active",
            serviced_by_eriscs: [0],
            producer: "worker",
            ring_buffer: makeL1Def(0x4000, 2, 64, "LowLatencyPacketHeaderT<0>"),
            fields: [{
                is_injection_channel: true,
                free_slots: makeStreamRegDef(0, "sender_free_slots"),
                producer_credit_return_noc: 0,
                producer_credit_return_cmd_buf: "wr_cmd_buf",
                connection: makeL1Def(0x4100, 1, 4, "ConnectionValue"),
                conn_info: makeL1Def(0x4200, 1, 32, "EDMChannelWorkerLocationInfo"),
                buffer_index_sem: makeL1Def(0x4300, 1, 16, "SenderChannelProducerCursor"),
                static_connection: false,
                live_check_skip: false,
            }],
        },
        {
            status: "active",
            serviced_by_eriscs: [0],
            producer: { kind: "sibling_router", router: "M0/C0/N0" },
            ring_buffer: null,
            fields: [{
                is_injection_channel: false,
                free_slots: null,
                producer_credit_return_noc: 0,
                producer_credit_return_cmd_buf: "wr_cmd_buf",
                connection: null,
                conn_info: null,
                buffer_index_sem: null,
                static_connection: true,
                live_check_skip: false,
            }],
        },
    ];
    /** @type {ReceiverChannel[]} */
    const vc0Receivers = [{
        status: "active",
        serviced_by_eriscs: [0],
        forwards_on_vc: [0, null, 1],
        ring_buffer: makeL1Def(0x5000, 2, 64, "LowLatencyPacketHeaderT<0>"),
        peer_receiver_slots: [{ base_address: 0x5000, num_slots: 2 }],
        fields: [{
            intermesh_ingress: null,
            forward_noc: 0,
            forward_data_cmd_buf: "wr_cmd_buf",
            forward_sync_cmd_buf: "wr_reg_cmd_buf",
            local_write_noc: 1,
            local_write_cmd_buf: "wr_cmd_buf",
            pkts_sent: makeStreamRegDef(1, "receiver_pkts_sent"),
            completion_group_size: 4,
            num_trids: 8,
            trid_start: 1,
        }],
    }];
    /** @type {DownstreamEdge[]} */
    const vc0Edges = [{
        number: 0,
        downstream_channel: "M0/C0/E0/vcs/vc0/senders/ch0",
        through_tensix_mux: true,
        fields: [{
            free_slots: makeStreamRegDef(2, "downstream_free_slots"),
            teardown_sem: null,
            landing_ring_buffer_base: 0x4000,
            landing_noc_x: 9,
            landing_noc_y: 4,
            landing_connection: 0x4100,
            landing_conn_info: 0x4200,
        }],
    }];
    /** @type {RouterVc[]} */
    const vcs = withChannels
        ? [
            {
                senders: vc0Senders,
                receivers: vc0Receivers,
                intra_chip_downstream_edges: vc0Edges,
                live_downstreams: liveDownstreams?.[0] ?? null,
                fields: [{
                    first_level_ack: true,
                    injection_min_free_slots: null,
                    forwarding_disabled: false,
                    downstream_sender_num_slots: 8,
                    opens_downstream_connections: true,
                    downstream_edm_size: 8,
                }],
            },
            {
                senders: [],
                receivers: [],
                intra_chip_downstream_edges: [],
                live_downstreams: liveDownstreams?.[1] ?? null,
                fields: [{
                    first_level_ack: false,
                    injection_min_free_slots: null,
                    forwarding_disabled: false,
                    downstream_sender_num_slots: 8,
                    opens_downstream_connections: false,
                    downstream_edm_size: 0,
                }],
            },
        ]
        : [];
    return {
        key: { direction, routing_plane: routingPlane },
        placement: {
            eth_chan: ethChan,
            logical_core: { x: 0, y: ethChan },
            virtual_core: { x: 9, y: ethChan },
        },
        link: {
            peer: peerPath,
            wrap: false,
            cross_host: crossHost,
            edge_capability: "intramesh_cardinal",
            dispatch_link: false,
        },
        channel_trimming_overrides_applied: false,
        eriscs: [{
            processor: "riscv_0",
            physical_erisc: 0,
            opt_level: "o3",
        }],
        credit_counters: {
            to_sender_ack: makeL1Def(0x6000, 1, 4, "uint32_t", true),
            to_sender_completion: makeL1Def(0x6100, 1, 4, "uint32_t", true),
            receiver_ack: makeL1Def(0x6200, 1, 4, "uint32_t", false),
            receiver_completion: makeL1Def(0x6300, 1, 4, "uint32_t", false),
        },
        vcs,
        leftover_l1: null,
        fields: [{
            edm_status: null,
            termination_signal: null,
            local_sync: null,
            local_tensix_sync: null,
            handshake: makeL1Def(0x7000, 1, 64, "HandshakeInfoView"),
            handshake_sender: true,
            erisc_sync: null,
            retrain_sync: null,
            notify_worker_src: null,
            my_direction: direction,
            has_tensix_extension: false,
            wait_for_host_signal: false,
            idle_context_switching: false,
            context_switch_interval: 0,
            handshake_context_switch_timeout: 0,
            txq_spin_wait_completion_ack: false,
            txq_accept_ahead: 0,
            txq_seq_update_timeout: 0,
            risc_cpu_data_cache: false,
            vc0_bubble_flow_control: false,
            speedy_vc0: false,
            forward_noc_vc: 0,
            local_write_noc_vc: 0,
            all_paths_use_same_noc: true,
            perf_telemetry: null,
            code_profiling: makeL1Def(0x7100, 2, 16, "CodeProfilingTimerResult"),
            channel_trimming_capture_enabled: false,
            channel_trimming_capture: null,
            channel_progress_log_enabled: withChannels,
            channel_progress_log: withChannels ? makeL1Def(0x7200, 1, 324, "ChannelProgressLog<14, 3, 3>") : null,
            local_handshake_master: true,
            handshake_enabled: true,
            context_switch_enabled: false,
            teardown_check_iterations: 16,
            telemetry_stats_mask: 0,
            telemetry_enabled: false,
            perf_telemetry_mode: 0,
            code_profiling_timers: 1,
            sender_txq: 0,
            receiver_txq: 0,
            intermesh_router: false,
            intermesh_edge: false,
            intramesh_edge: true,
            mesh_x_size: 2,
            mesh_y_size: 1,
        }],
    };
}

/**
 * @param {{
 *   mpiRank?: number;
 *   worldSize?: number;
 *   captureId?: string;
 *   binSize?: number;
 *   localChipId?: number;
 *   peerForChip0?: string | null;
 *   peerForChip1?: string | null;
 *   routerCaptureStatus?: RouterReadStatus;
 *   routerVerdict?: RouterActivity;
 *   discoverySkipped?: DiscoverySkippedCore[];
 *   findings?: FindingRecord[];
 * }} [options]
 * @returns {DecodedFile}
 */
function makeDecodedFile({
    mpiRank = 0,
    worldSize = 2,
    captureId = "20261210T010000Z",
    binSize = 4096,
    localChipId = 0,
    peerForChip0 = "M0/C1/W0",
    peerForChip1 = "M0/C0/E0",
    routerCaptureStatus = "complete",
    routerVerdict = "running",
    discoverySkipped = [],
    findings = [],
} = {}) {
    /** @type {LocalChip | null} */
    const localChip0 = localChipId === 0
        ? {
            physical_chip_id: 10,
            asic_id: "0xaaa",
            z_port_role: "none",
            local_sync: { master: "M0/C0/E0", num_routers: 1, router_channels_mask: 0x10 },
            routers: [makeRouterManifest({ direction: "east", ethChan: 4, peerPath: peerForChip0, crossHost: true })],
        }
        : null;
    /** @type {LocalChip | null} */
    const localChip1 = localChipId === 1
        ? {
            physical_chip_id: 11,
            asic_id: "0xbbb",
            z_port_role: "none",
            local_sync: null,
            routers: [makeRouterManifest({
                direction: "west",
                ethChan: 5,
                peerPath: peerForChip1,
                crossHost: true,
                withChannels: false,
                liveDownstreams: null,
            })],
        }
        : null;

    const routerPath = localChipId === 0 ? "M0/C0/E0" : "M0/C1/W0";

    /** @type {Record<string, DecodedRegion>} */
    const regions = localChipId === 0
        ? {
            "vcs/vc0/senders/ch0/fields/erisc0/free_slots": makeActiveRead({
                kind: "stream_count",
                raw: 0x8006,
                count: 6,
                signed_count: null,
                depth: 8,
                detail: { kind: "sender_free_slots_detail", unsent: 2 },
            }),
            "vcs/vc0/senders/ch0/fields/erisc0/connection": makeActiveRead({
                kind: "l1_elements",
                elements: ["open_connection_value"],
            }),
            "vcs/vc0/senders/ch0/fields/erisc0/conn_info": makeActiveRead({
                kind: "l1_elements",
                elements: [{
                    kind: "edm_channel_worker_location_info",
                    worker_semaphore_address: 0x1000,
                    align_pad_0: 0,
                    align_pad_1: 0,
                    align_pad_2: 0,
                    worker_teardown_semaphore_address: 0x1010,
                    align_pad_3: 0,
                    align_pad_4: 0,
                    align_pad_5: 0,
                    worker_xy: { x: 2, y: 3 },
                    align_pad_6: 0,
                    align_pad_7: 0,
                    align_pad_8: 0,
                    edm_read_counter: 9,
                    align_pad_9: 0,
                    align_pad_10: 0,
                    align_pad_11: 0,
                }],
            }),
            "vcs/vc0/senders/ch0/fields/erisc0/buffer_index_sem": makeActiveRead({
                kind: "l1_elements",
                elements: [{
                    kind: "sender_channel_producer_cursor",
                    write_counter: 12,
                    write_index: 4,
                    align_pad_0: 0,
                    align_pad_1: 0,
                }],
            }),
            "vcs/vc0/senders/ch0/ring_buffer": makeActiveRead({
                kind: "l1_elements",
                elements: [
                    {
                        kind: "packet_header_view",
                        src_ch_id: 0,
                        payload_size_bytes: 0,
                        noc_send_type: "noc_unicast_write",
                        command: null,
                        route: { kind: "route1d", actions: ["noop"] },
                    },
                    {
                        kind: "packet_header_view",
                        src_ch_id: 0,
                        payload_size_bytes: 64,
                        noc_send_type: "noc_unicast_write",
                        command: { kind: "unicast_command", noc: { x: 1, y: 2, address: 0x2000 } },
                        route: { kind: "route1d", actions: ["forward_only", "write_only"] },
                    },
                ],
            }),
            "vcs/vc0/receivers/ch0/fields/erisc0/pkts_sent": makeActiveRead({
                kind: "stream_count",
                raw: 7,
                count: 7,
                signed_count: null,
                depth: 8,
                detail: { kind: "receiver_pkts_sent_detail", credit_mode: "completion" },
            }),
            "vcs/vc0/intra_chip_downstream_edges/edge0/fields/erisc0/free_slots": makeActiveRead({
                kind: "stream_count",
                raw: 5,
                count: 5,
                signed_count: null,
                depth: 8,
                detail: { kind: "downstream_free_slots_detail", uncredited: 3 },
            }),
            "credit_counters/to_sender_ack": makeActiveRead({
                kind: "l1_elements",
                elements: [11],
            }),
            "credit_counters/to_sender_completion": makeActiveRead({
                kind: "l1_elements",
                elements: [10],
            }),
            "credit_counters/receiver_ack": { kind: "decoded_inactive_l1", at: 0x900, bytes: { size_bytes: 4, nonzero_bytes: 0 } },
            "credit_counters/receiver_completion": { kind: "decoded_unread", reason: "outside_captured_l1" },
        }
        : {};

    return {
        header: {
            decoded_version: 1,
            file_kind: "fabric_decoded",
            manifest_version: 1,
            inputs: {
                manifest: { file: `fabric_manifest_rank_${mpiRank + 1}_of_${worldSize}.json`, size_bytes: 512, blake3: "00" },
                capture_record: { file: `fabric_capture_rank_${mpiRank + 1}_of_${worldSize}.json`, size_bytes: 256, blake3: "11" },
                bin: { file: `fabric_capture_rank_${mpiRank + 1}_of_${worldSize}.bin`, size_bytes: binSize, blake3: "22" },
            },
            capture: {
                capture_id: captureId,
                git_sha: "abcdef1234567890",
                cluster_id: "cluster-1",
                started_at: "2026-12-10T01:00:00Z",
                finished_at: "2026-12-10T01:00:02Z",
                rounds: { num_rounds: 3, interval_ms: 5 },
                discovery_skipped_cores: discoverySkipped,
            },
            decode: {
                git_sha: "abcdef1234567890",
                git_dirty: false,
                version: "0.1",
                build_type: "Release",
                decoded_at: "2026-12-10T01:00:03Z",
            },
            coverage: {
                num_routers: 1,
                num_routers_complete: routerCaptureStatus === "complete" ? 1 : 0,
                num_routers_partial: routerCaptureStatus === "partial" ? 1 : 0,
                num_routers_not_read: routerCaptureStatus === "not_read" ? 1 : 0,
                num_regions: 10,
                num_regions_unread: 1,
            },
        },
        field_categories: {
            router: { handshake: "lifecycle", code_profiling: "diagnostics" },
            vc: {
                first_level_ack: "kernel_params",
                forwarding_disabled: "kernel_params",
            },
            sender_channel: {
                is_injection_channel: "kernel_params",
                free_slots: "flow_control",
                connection: "control_info",
                conn_info: "control_info",
                buffer_index_sem: "flow_control",
            },
            receiver_channel: {
                pkts_sent: "flow_control",
                completion_group_size: "kernel_params",
            },
            downstream_edge: { free_slots: "flow_control" },
        },
        manifest: {
            run: {
                run_id: "20261210T005900Z",
                mpi_rank: mpiRank,
                world_size: worldSize,
                subcontext: null,
                host_name: `host-${mpiRank}`,
                written_at: "2026-12-10T00:59:00Z",
                build: {
                    git_sha: "abcdef1234567890",
                    git_sha_short: "abcdef1234",
                    git_dirty: false,
                    version: "0.1",
                    build_type: "Release",
                },
            },
            fabric: {
                config: {
                    fabric_config: "fabric_2d",
                    reliability_mode: "strict_system_health_setup_mode",
                    num_routing_planes: 1,
                    fabric_tensix_config: "disabled",
                    fabric_udm_mode: "disabled",
                    fabric_manager: "default",
                    router_config: {
                        max_packet_payload_size_bytes: 4064,
                    },
                    mesh_id: 0,
                    host_rank: mpiRank,
                },
                topology: "mesh",
                routing: { kind: "routing2d", route_buffer_size: 32 },
                packet_header: "LowLatencyPacketHeaderT<0>",
                packet_header_size_bytes: 32,
                max_payload_size_bytes: 4064,
                channel_buffer_size_bytes: 4096,
                multi_txq: false,
                host_clears: [],
                intermesh_vc: {
                    mode: "disabled",
                    requires_vc1: false,
                    requires_vc1_full_mesh: false,
                    requires_vc1_mesh_pass_through: false,
                    requires_vc2: false,
                    requires_host_rdma: false,
                    vc2_forwards: false,
                    intermesh_vc_disabled: true,
                },
                credit_transport: {
                    vc0_uses_counters: true,
                    vc1_uses_counters: false,
                    vc2_uses_counters: false,
                    stream_registers_available: true,
                },
            },
            arch: {
                name: "wormhole_b0",
                l1: { address: 0, size_bytes: 0x40000 },
                l1_areas: {
                    heartbeat: makeL1Def(0x7f00, 1, 4, "uint32_t"),
                    fabric_telemetry: makeL1Def(0x8100, 1, 128, "FabricTelemetryView"),
                    routing_table: makeL1Def(0x8000, 1, 16, "RouterStateView"),
                    eth_fw_mailbox: null,
                    base_fw_port_status: null,
                    base_fw_train_status: null,
                    base_fw_retrain_count: null,
                    base_fw_rx_link_up: null,
                    base_fw_postcode: null,
                },
                heartbeat_protocol: { magic: 0xabc00000, magic_mask: 0xffff0000, period_iters: 1024 },
                core_registers: {
                    soft_reset: { address: 0xffb121b0, reset_masks: [0x1] },
                    wall_clock_low: { address: 0xffb121f0 },
                    wall_clock_high: { address: 0xffb121f8 },
                },
                fabric_telemetry_version: 1,
                noc_address: { local_bits: 36, node_id_bits: 6 },
            },
            meshes: [{
                mesh_id: 0,
                shape: [1, 2],
                torus: { x: false, y: false },
                express_axis: "none",
                chips: [
                    { chip_id: 0, mesh_coord: [0, 0], host_rank: 0, local: localChip0 },
                    { chip_id: 1, mesh_coord: [0, 1], host_rank: 1, local: localChip1 },
                ],
            }],
        },
        decoded: {
            findings,
            chips: {},
            routers: {
                [routerPath]: {
                    analysis: {
                        capture: {
                            status: routerCaptureStatus,
                            reason: null,
                            regions: { decoded: 8, inactive: 1, unread: 1 },
                        },
                        activity: {
                            loop_heartbeat: { path: "fields/erisc0/edm_status", reads: [], moved: true },
                            telemetry_heartbeats: [],
                            verdict: routerVerdict,
                            stopped: [],
                        },
                        directions: null,
                        routing_table: null,
                    },
                    regions,
                    arch_areas: {
                        heartbeat: makeActiveRead({ kind: "l1_elements", elements: [0xabc00005] }),
                        routing_table: makeActiveRead({
                            kind: "l1_elements",
                            elements: [{ kind: "router_state_view", state: "running", command: "run" }],
                        }),
                        fabric_telemetry: { kind: "decoded_unread", reason: "not_in_record" },
                    },
                    sender_channel_analyses: localChipId === 0
                        ? [[
                            {
                                slots: {
                                    record: { next_slot_addr: 0x4000, sent: 10, completed: 8, first_level_acked: 9 },
                                    credit_mode: "first_level_ack",
                                    free_slots: 1,
                                    state: {
                                        kind: "slot_ring",
                                        next_slot: 0,
                                        pending: 1,
                                        held: 1,
                                        overlap: 0,
                                        states: [["written_not_sent"], ["sent_awaiting_credit"]],
                                    },
                                },
                                uncredited_at_peer: {
                                    value: 1,
                                    producer_edge: "M0/C0/N0/vcs/vc0/intra_chip_downstream_edges/edge0",
                                    producer_uncredited: 3,
                                    unsent: 2,
                                    read_apart_ns: 450,
                                },
                            },
                            { slots: null, uncredited_at_peer: null },
                        ]]
                        : [],
                    receiver_channel_analyses: localChipId === 0
                        ? [[
                            {
                                slots: {
                                    record: { next_index: 1, uncredited: 0, packets_ready: 0 },
                                    credit_mode: "completion",
                                    pkts_sent: null,
                                    state: "register_unread",
                                },
                            },
                        ]]
                        : [],
                    handshakes: localChipId === 0 ? [{ erisc: 0, analysis: { complete: true } }] : [],
                    code_profiling_timers: localChipId === 0 ? [{ erisc: 0, analysis: { enabled: [true, false] } }] : [],
                    telemetry: { written: { bandwidth: false, erisc: [] } },
                    header_slots: localChipId === 0
                        ? {
                            "vcs/vc0/senders/ch0/ring_buffer": {
                                slots: [
                                    { written: false, path: null },
                                    {
                                        written: true,
                                        path: [
                                            {
                                                kind: "hop",
                                                chip: "M0/C1",
                                                router: "M0/C1/W0",
                                                vc: 0,
                                                from: null,
                                                reads: null,
                                                action: "write_only",
                                                delivers: true,
                                                end: "delivered",
                                            },
                                        ],
                                    },
                                ],
                            },
                        }
                        : {},
                },
            },
        },
    };
}

/**
 * @param {{ number: number; decoded: DecodedFile }[]} rankEntries
 * @param {number[]} [missingRankNumbers]
 * @param {string[]} [warnings]
 * @returns {LoadedCapture}
 */
function makeLoadedCapture(rankEntries, missingRankNumbers = [], warnings = []) {
    const worldSize = rankEntries.length + missingRankNumbers.length;
    return {
        captureListing: { capture_id: "20261210T010000Z", folder: "captures", runs: [] },
        run: { run_id: "20261210T005900Z", folder: "runs/1", ranks: [] },
        ranks: rankEntries.map(({ number, decoded }) => ({
            number,
            rankFile: {
                rank: number,
                world_size: worldSize,
                decoded: { name: `fabric_decoded_rank_${number}_of_${worldSize}.json`, size_bytes: 100, url: "" },
            },
            decoded,
            captureId: decoded.header.capture.capture_id,
        })),
        missingRankNumbers,
        warnings,
    };
}

test("describeDecodedFile extracts DecodedFile header metadata and handles malformed input", () => {
    const file = makeDecodedFile({ mpiRank: 1, worldSize: 4, captureId: "20261210T020000Z" });
    assert.deepEqual(describeDecodedFile(file), {
        fileKind: "fabric_decoded",
        decodedVersion: 1,
        mpiRank: 1,
        worldSize: 4,
        captureId: "20261210T020000Z",
    });

    assert.deepEqual(describeDecodedFile(null), {
        fileKind: null,
        decodedVersion: null,
        mpiRank: null,
        worldSize: null,
        captureId: null,
    });
    assert.equal(describeDecodedFile({ header: { file_kind: "other" } }).fileKind, "other");
});

test("DecodedRegion reader helpers narrow variants and reject mismatches", () => {
    const activeStream = makeActiveRead({
        kind: "stream_count",
        raw: 3,
        count: 3,
        signed_count: null,
        depth: 8,
        detail: "plain_stream_count_detail",
    });
    assert.equal(readStreamCount(activeStream)?.count, 3);
    assert.equal(readStreamCount(activeStream)?.detail, "plain_stream_count_detail");
    assert.deepEqual(readL1Elements(activeStream), []);

    const activeStruct = makeActiveRead({
        kind: "l1_elements",
        elements: [{ kind: "router_state_view", state: "running", command: "run" }],
    });
    assert.equal(readFirstL1Struct(activeStruct, "router_state_view")?.state, "running");
    assert.equal(readFirstL1Struct(activeStruct, "packet_header_view"), null);
    assert.equal(readStreamCount(activeStruct), null);

    assert.equal(fullReadValue({ kind: "decoded_active", full: null, rounds: null }), null);
    assert.equal(fullReadValue({ kind: "decoded_inactive_l1", at: 0, bytes: { size_bytes: 4, nonzero_bytes: 0 } }), null);
    assert.equal(fullReadValue({ kind: "decoded_inactive_reg", at: 0, raw: 0 }), null);
    assert.equal(fullReadValue({ kind: "decoded_unread", reason: "chip_missing" }), null);
});

test("buildCaptureModel joins multi-rank DecodedFiles, channels, edges, credits, and links", () => {
    const rank1 = makeDecodedFile({
        mpiRank: 0,
        worldSize: 2,
        localChipId: 0,
        routerVerdict: "stuck",
        discoverySkipped: [{ asic_id: "0xaaa", core: { x: 9, y: 4 }, reason: "heartbeat stalled" }],
        findings: [{
            severity: "warning",
            origin: "decode",
            code: "connected_not_live",
            message: "edge not live",
            paths: ["M0/C0/E0"],
        }],
    });
    const rank2 = makeDecodedFile({
        mpiRank: 1,
        worldSize: 2,
        localChipId: 1,
        routerCaptureStatus: "partial",
        routerVerdict: "running",
    });

    const model = buildCaptureModel(makeLoadedCapture([
        { number: 1, decoded: rank1 },
        { number: 2, decoded: rank2 },
    ]));

    assert.equal(model.meshes.size, 1);
    const mesh = model.meshes.get("M0");
    assert.ok(mesh);
    assert.equal(mesh.meshId, 0);
    assert.equal(mesh.chips.length, 2);
    assert.ok(mesh.counterCreditVcs.has("vc0"));

    const chip0 = model.chipsByPath.get("M0/C0");
    const chip1 = model.chipsByPath.get("M0/C1");
    assert.ok(chip0);
    assert.ok(chip1);
    assert.equal(chip0.ownerRankNumber, 1);
    assert.equal(chip1.ownerRankNumber, 2);
    assert.deepEqual(chip0.localSync, { masterPath: "M0/C0/E0", numRouters: 1 });

    // Confirmed bidirectional cross-rank link between M0/C0/E0 and M0/C1/W0.
    assert.equal(model.links.length, 1);
    assert.equal(model.links[0].check, "both_ends");
    assert.equal(model.links[0].crossRank, true);
    assert.equal(model.linkByRouterPath.get("M0/C0/E0"), model.links[0]);
    assert.equal(model.linkByRouterPath.get("M0/C1/W0"), model.links[0]);

    const routerE0 = model.routersByPath.get("M0/C0/E0");
    const routerW0 = model.routersByPath.get("M0/C1/W0");
    assert.ok(routerE0);
    assert.ok(routerW0);
    assert.equal(routerE0.verdict, "stuck");
    assert.equal(routerE0.captureStatus, "complete");
    assert.equal(routerE0.progressLogEnabled, true);
    assert.equal(routerW0.progressLogEnabled, false);
    const handshakeField = routerE0.fields.erisc0.handshake;
    assert.ok(handshakeField && handshakeField.kind === "l1");
    assert.deepEqual(handshakeField.region.analysis, { complete: true });
    const profilingField = routerE0.fields.erisc0.code_profiling;
    assert.ok(profilingField && profilingField.kind === "l1");
    assert.deepEqual(profilingField.region.analysis, { enabled: [true, false] });
    assert.equal(routerE0.routerState?.state, "running");
    assert.equal(routerE0.routerState?.command, "run");

    // liveDirectionsOnVc handles known VCs, unknown VCs, and 1D (null).
    assert.deepEqual(liveDirectionsOnVc(routerE0, "vc0"), ["east"]);
    assert.deepEqual(liveDirectionsOnVc(routerE0, "vc2"), []);
    assert.equal(liveDirectionsOnVc(routerW0, "vc0"), null);

    // Sender channels: worker & sibling_router producers, analyses, credits, and slot headers.
    assert.equal(routerE0.senders.length, 2);
    const sender = routerE0.senders[0];
    assert.deepEqual(sender.producer, { kind: "worker", routerPath: null });
    assert.deepEqual(routerE0.senders[1].producer, { kind: "sibling_router", routerPath: "M0/C0/N0" });
    assert.equal(sender.isInjection, true);
    assert.equal(sender.firstLevelAck, true);
    assert.equal(sender.freeSlots?.count, 6);
    assert.ok(sender.freeSlots && typeof sender.freeSlots.detail !== "string" && sender.freeSlots.detail.kind === "sender_free_slots_detail");
    assert.equal(sender.freeSlots.detail.unsent, 2);
    assert.equal(sender.connection, "open_connection_value");
    assert.equal(sender.connectionInfo?.edm_read_counter, 9);
    assert.equal(sender.producerCursor?.write_counter, 12);
    assert.deepEqual(sender.uncreditedAtPeer, {
        value: 1,
        producer_edge: "M0/C0/N0/vcs/vc0/intra_chip_downstream_edges/edge0",
        producer_uncredited: 3,
        unsent: 2,
        read_apart_ns: 450,
    });
    assert.equal(sender.slots?.credit_mode, "first_level_ack");
    assert.ok(sender.slots && typeof sender.slots.state !== "string" && sender.slots.state.kind === "slot_ring");
    assert.deepEqual(sender.slots.state.states, [["written_not_sent"], ["sent_awaiting_credit"]]);
    assert.equal(routerE0.senders[1].slots, null);
    assert.deepEqual(sender.credits, [
        { name: "completed", array: "to_sender_completion", index: 0 },
        { name: "acked", array: "to_sender_ack", index: 0 },
    ]);
    assert.ok(sender.slotHeaders);
    assert.equal(sender.slotHeaders.length, 2);
    assert.equal(sender.slotHeaders[0], null);
    assert.equal(sender.slotHeaders[1]?.header.payload_size_bytes, 64);
    assert.equal(sender.slotHeaders[1]?.header.command?.kind, "unicast_command");
    assert.equal(sender.slotHeaders[1]?.path?.[0]?.kind, "hop");

    // Receiver channel reads fields (completionGroupSize, forwardingDisabled), filters nulls from forwards_on_vc, and reads StreamCount detail.
    assert.equal(routerE0.receivers.length, 1);
    const receiver = routerE0.receivers[0];
    assert.equal(receiver.slotHeaders, null);
    assert.deepEqual(receiver.forwardsOnVcs, ["vc0", "vc1"]);
    assert.equal(receiver.completionGroupSize, 4);
    assert.equal(receiver.forwardingDisabled, false);
    assert.equal(receiver.packetsSent?.count, 7);
    assert.ok(receiver.packetsSent && typeof receiver.packetsSent.detail !== "string" && receiver.packetsSent.detail.kind === "receiver_pkts_sent_detail");
    assert.equal(receiver.packetsSent.detail.credit_mode, "completion");
    assert.equal(receiver.slots?.state, "register_unread");
    assert.equal(receiver.slots?.record?.next_index, 1);

    // Edge preserves throughTensixMux, parsed downstream channel path, and freeSlots StreamCount.
    assert.equal(routerE0.edges.length, 1);
    assert.deepEqual(routerE0.edges[0].downstream, {
        routerPath: "M0/C0/E0",
        vc: "vc0",
        name: "ch0",
        path: "M0/C0/E0/vcs/vc0/senders/ch0",
    });
    assert.equal(routerE0.edges[0].throughTensixMux, true);
    assert.equal(routerE0.edges[0].freeSlots?.count, 5);
    assert.ok(routerE0.edges[0].freeSlots && typeof routerE0.edges[0].freeSlots.detail !== "string" && routerE0.edges[0].freeSlots.detail.kind === "downstream_free_slots_detail");
    assert.equal(routerE0.edges[0].freeSlots.detail.uncredited, 3);
    // VC fields are categorized and exposed per VC.
    assert.deepEqual(routerE0.vcFields.vc0.erisc0.first_level_ack, {
        name: "first_level_ack",
        category: "kernel_params",
        kind: "flag",
        value: true,
    });

    // Coverage, findings, and discovery skipped cores matched to routers.
    assert.deepEqual(model.coverage, {
        routers: 2,
        routersComplete: 1,
        routersPartial: 1,
        routersNotRead: 0,
        regions: 20,
        regionsUnread: 2,
    });
    assert.equal(model.findings.length, 1);
    assert.equal(model.findings[0].rankNumber, 1);
    assert.equal(model.discoverySkippedCores.length, 1);
    assert.equal(model.discoverySkippedCores[0].router, routerE0);
});

test("buildCaptureModel flags unloaded peer ranks and disagreeing link ends", () => {
    const rank1Only = makeDecodedFile({ mpiRank: 0, worldSize: 2, localChipId: 0 });
    const partialModel = buildCaptureModel(makeLoadedCapture([{ number: 1, decoded: rank1Only }], [2]));
    assert.equal(partialModel.chipsByPath.get("M0/C1")?.ownerRankNumber, null);
    assert.equal(partialModel.links.length, 1);
    assert.equal(partialModel.links[0].check, "peer_not_loaded");

    const rank1 = makeDecodedFile({ mpiRank: 0, worldSize: 2, localChipId: 0, peerForChip0: "M0/C1/W0" });
    const rank2Mismatch = makeDecodedFile({ mpiRank: 1, worldSize: 2, localChipId: 1, peerForChip1: "M0/C0/N0" });
    const mismatchModel = buildCaptureModel(makeLoadedCapture([
        { number: 1, decoded: rank1 },
        { number: 2, decoded: rank2Mismatch },
    ]));
    assert.equal(mismatchModel.links.length, 2);
    assert.equal(mismatchModel.linkByRouterPath.get("M0/C0/E0")?.check, "ends_disagree");
    assert.equal(mismatchModel.linkByRouterPath.get("M0/C1/W0")?.check, "peer_not_loaded");
});

test("loadCapture validates headers, reports missing ranks as warnings, and rejects bad files", async () => {
    /** @type {CaptureListing} */
    const captureListing = { capture_id: "20261210T010000Z", folder: "captures", runs: [] };

    /**
     * @param {Record<string, string>} textByName
     * @returns {CaptureSource}
     */
    function makeSource(textByName) {
        return {
            kind: "served",
            async listCaptures() { throw new Error("unused"); },
            async readDecodedText(rankFile) { return textByName[rankFile.decoded.name]; },
        };
    }

    // Missing rank 2 -> succeeds with one warning.
    const validRank1 = makeDecodedFile({ mpiRank: 0, worldSize: 2 });
    /** @type {RunListing} */
    const partialRun = {
        run_id: "r1",
        folder: "runs/r1",
        ranks: [{
            rank: 1,
            world_size: 2,
            decoded: { name: "fabric_decoded_rank_1_of_2.json", size_bytes: 100, url: "" },
        }],
    };
    const loaded = await loadCapture(
        makeSource({ "fabric_decoded_rank_1_of_2.json": JSON.stringify(validRank1) }),
        captureListing,
        partialRun,
    );
    assert.deepEqual(loaded.missingRankNumbers, [2]);
    assert.equal(loaded.warnings.length, 1);

    // Wrong decoded_version -> CaptureLoadError.
    const wrongVersion = makeDecodedFile({ mpiRank: 0, worldSize: 1 });
    wrongVersion.header.decoded_version = 99;
    /** @type {RunListing} */
    const singleRun = {
        run_id: "r1",
        folder: "runs/r1",
        ranks: [{
            rank: 1,
            world_size: 1,
            decoded: { name: "fabric_decoded_rank_1_of_1.json", size_bytes: 100, url: "" },
        }],
    };
    await assert.rejects(
        () => loadCapture(
            makeSource({ "fabric_decoded_rank_1_of_1.json": JSON.stringify(wrongVersion) }),
            captureListing,
            singleRun,
        ),
        CaptureLoadError,
    );

    // Missing capture_id -> CaptureLoadError.
    const missingCaptureId = makeDecodedFile({ mpiRank: 0, worldSize: 1, captureId: "" });
    await assert.rejects(
        () => loadCapture(
            makeSource({ "fabric_decoded_rank_1_of_1.json": JSON.stringify(missingCaptureId) }),
            captureListing,
            singleRun,
        ),
        CaptureLoadError,
    );

    // Mismatched capture_id across ranks -> CaptureLoadError.
    const rank1A = makeDecodedFile({ mpiRank: 0, worldSize: 2, captureId: "20261210T010000Z" });
    const rank2B = makeDecodedFile({ mpiRank: 1, worldSize: 2, captureId: "20261210T020000Z" });
    /** @type {RunListing} */
    const twoRankRun = {
        run_id: "r1",
        folder: "runs/r1",
        ranks: [
            {
                rank: 1,
                world_size: 2,
                decoded: { name: "fabric_decoded_rank_1_of_2.json", size_bytes: 100, url: "" },
            },
            {
                rank: 2,
                world_size: 2,
                decoded: { name: "fabric_decoded_rank_2_of_2.json", size_bytes: 100, url: "" },
            },
        ],
    };
    await assert.rejects(
        () => loadCapture(
            makeSource({
                "fabric_decoded_rank_1_of_2.json": JSON.stringify(rank1A),
                "fabric_decoded_rank_2_of_2.json": JSON.stringify(rank2B),
            }),
            captureListing,
            twoRankRun,
        ),
        CaptureLoadError,
    );
});
