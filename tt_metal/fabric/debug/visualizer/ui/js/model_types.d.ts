// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// UI model types and strictly-checked aliases extracted from decoded_types.d.ts.

import type {
    CaptureCoverage,
    ChannelStatus,
    ChipRoutingAnalysis,
    ChipRoutingTable,
    CodeProfilingTimersAnalysis,
    CoreCoordinates,
    CreditCounterArray,
    DecodedFile,
    DecodedRead,
    DecodedRouterData,
    EdgeCapability,
    Erisc,
    EthChanDirections,
    FabricConfig,
    FieldCategory,
    FindingRecord,
    HandshakeAnalysis,
    HeaderSlot,
    L1,
    MeshTorus,
    ReceiverSlots,
    RouterActivity,
    RouterActivityVerdict,
    RouterReadStatus,
    SenderSlots,
    StreamReg,
    TelemetryAnalysis,
    Topology,
    UncreditedAtPeer,
    VcDirections,
    ZPortRole,
} from "./decoded_types.js";

// Constrained variant extractors: renaming or removing a `kind` literal in C++ fails tsc on the alias line rather
// than silently evaluating to `never`.
type VariantOf<U extends { kind: string }, K extends U["kind"]> = Extract<U, { kind: K }>;
type StructAlternative<U, K extends Extract<U, { kind: string }>["kind"]> = Extract<U, { kind: K }>;

// ---------- Decoded variant aliases ----------

export type DecodedRegion = DecodedRouterData["regions"][string];
export type DecodedActive = VariantOf<DecodedRegion, "decoded_active">;
export type DecodedInactiveL1 = VariantOf<DecodedRegion, "decoded_inactive_l1">;
export type DecodedInactiveReg = VariantOf<DecodedRegion, "decoded_inactive_reg">;
export type DecodedUnread = VariantOf<DecodedRegion, "decoded_unread">;

export type ReadValue = DecodedRead["value"];
export type L1Elements = VariantOf<ReadValue, "l1_elements">;
export type ByteCountsValue = VariantOf<ReadValue, "byte_counts">;
export type StreamCount = VariantOf<ReadValue, "stream_count">;
export type EriscSync = VariantOf<ReadValue, "erisc_sync">;
export type StreamValue = VariantOf<ReadValue, "stream_value">;
export type StreamCountDetail = StreamCount["detail"];

export type DecodedElement = L1Elements["elements"][number];
export type PacketHeaderView = StructAlternative<DecodedElement, "packet_header_view">;
export type NocCommand = NonNullable<PacketHeaderView["command"]>;
export type PacketRoute = PacketHeaderView["route"];
export type WorkerLocationInfo = StructAlternative<DecodedElement, "edm_channel_worker_location_info">;
export type ProducerCursor = StructAlternative<DecodedElement, "sender_channel_producer_cursor">;
export type RouterStateView = StructAlternative<DecodedElement, "router_state_view">;
export type ChannelProgressLog = StructAlternative<DecodedElement, "channel_progress_log">;

export type SlotRingState = SenderSlots["state"];
export type SlotRing = StructAlternative<SlotRingState, "slot_ring">;

export type PathNode = NonNullable<HeaderSlot["path"]>[number];
export type RoutingTableMode = ChipRoutingTable["mode"];
export type DirectionEntry = NonNullable<ChipRoutingTable["intra_mesh_directions"][number]>;

// ---------- Sources and loader ----------

export interface ServedFileEntry {
    name: string;
    size_bytes: number;
    url: string;
}

export interface PickedFileEntry {
    name: string;
    size_bytes: number;
    file: File;
}

export type FileEntry = ServedFileEntry | PickedFileEntry;

export interface RankFileListing {
    rank: number;
    world_size: number;
    decoded: FileEntry;
}

export interface RunListing {
    run_id: string | null;
    folder: string;
    ranks: RankFileListing[];
}

export interface CaptureListing {
    capture_id: string;
    folder: string;
    runs: RunListing[];
}

export interface SourceListing {
    root: string;
    search_stopped_early: boolean;
    captures: CaptureListing[];
}

export interface PickedFile {
    path: string;
    file: File;
}

export interface CaptureSource {
    kind: "served" | "folder";
    listCaptures(): Promise<SourceListing>;
    readDecodedText(rankFile: RankFileListing, onProgress?: (bytesRead: number) => void): Promise<string>;
}

export interface LoadProgress {
    rankFile: RankFileListing;
    step: "reading" | "parsing";
    bytesDone: number;
    totalBytes: number;
}

export interface LoadedRank {
    number: number;
    rankFile: RankFileListing;
    decoded: DecodedFile;
    captureId: string;
}

export interface LoadedCapture {
    captureListing: CaptureListing;
    run: RunListing;
    ranks: LoadedRank[];
    missingRankNumbers: number[];
    warnings: string[];
}

export interface DescribedDecodedFile {
    fileKind: string | null;
    decodedVersion: number | null;
    mpiRank: number | null;
    worldSize: number | null;
    captureId: string | null;
}

// ---------- Joined capture model ----------

export type DirectionCode = "N" | "E" | "S" | "W" | "Z";
export type CreditCounterOwner = "own_sender_channel" | "peer_sender_channel";
export type LinkCheck = "both_ends" | "ends_disagree" | "peer_not_loaded";
export type RegionAnalysis = HandshakeAnalysis | CodeProfilingTimersAnalysis | TelemetryAnalysis;

export interface L1RegionModel {
    def: L1;
    decoded: DecodedRegion | null;
    analysis: RegionAnalysis | null;
}

export interface StreamRegRegionModel {
    def: StreamReg;
    decoded: DecodedRegion | null;
    analysis: null;
}

export type FieldModel =
    | { name: string; category: FieldCategory | null; kind: "flag"; value: boolean }
    | { name: string; category: FieldCategory | null; kind: "number"; value: number }
    | { name: string; category: FieldCategory | null; kind: "name"; value: string }
    | { name: string; category: FieldCategory | null; kind: "stream_reg"; region: StreamRegRegionModel }
    | { name: string; category: FieldCategory | null; kind: "l1"; region: L1RegionModel };

export type FieldsByErisc = Record<string, Record<string, FieldModel | null>>;

export interface SlotHeaderModel {
    header: PacketHeaderView;
    path: PathNode[] | null;
}

export interface ProducerModel {
    kind: "worker" | "tensix_mux" | "sibling_router";
    routerPath: string | null;
}

export interface ChannelCreditModel {
    name: "completed" | "acked";
    array: CreditCounterArray;
    index: number;
}

export interface ChannelBase {
    vc: string;
    name: string;
    compactIndex: number;
    status: ChannelStatus;
    servicedBy: string[];
    ringBuffer: L1RegionModel | null;
    slotHeaders: (SlotHeaderModel | null)[] | null;
    fields: FieldsByErisc;
}

export interface SenderChannelModel extends ChannelBase {
    kind: "sender";
    producer: ProducerModel | null;
    isInjection: boolean;
    firstLevelAck: boolean;
    freeSlots: StreamCount | null;
    connection: string | null;
    connectionInfo: WorkerLocationInfo | null;
    producerCursor: ProducerCursor | null;
    slots: SenderSlots | null;
    uncreditedAtPeer: UncreditedAtPeer | null;
    credits: ChannelCreditModel[];
}

export interface ReceiverChannelModel extends ChannelBase {
    kind: "receiver";
    forwardsOnVcs: string[];
    packetsSent: StreamCount | null;
    completionGroupSize: number | null;
    forwardingDisabled: boolean;
    slots: ReceiverSlots | null;
}

export type ChannelModel = SenderChannelModel | ReceiverChannelModel;

export interface ChannelPathRef {
    routerPath: string | null;
    vc: string | null;
    name: string | null;
    path: string | null;
}

export interface EdgeModel {
    name: string;
    vc: string;
    downstream: ChannelPathRef;
    throughTensixMux: boolean;
    fields: FieldsByErisc;
    freeSlots: StreamCount | null;
}

export interface CreditCounterModel {
    name: CreditCounterArray;
    address: number;
    active: boolean;
    elements: number[];
    indexedBy: CreditCounterOwner;
}

export interface RouterLinkModel {
    peerPath: string;
    wrap: boolean;
    crossRank: boolean;
    edgeCapability: EdgeCapability;
    dispatchLink: boolean;
}

export interface RouterModel {
    name: string;
    path: string;
    chip: ChipModel;
    direction: DirectionCode | null;
    plane: number;
    rankNumber: number;
    ethChannel: number;
    logicalCore: CoreCoordinates;
    virtualCore: CoreCoordinates;
    link: RouterLinkModel | null;
    numActiveEriscs: number;
    eriscs: { name: string; facts: Erisc }[];
    liveDirectionsByVc: Record<string, EthChanDirections[]> | null;
    vcFields: Record<string, FieldsByErisc>;
    fields: FieldsByErisc;
    l1Areas: Record<string, L1RegionModel>;
    capture: CaptureCoverage | null;
    captureStatus: RouterReadStatus;
    activity: RouterActivityVerdict | null;
    verdict: RouterActivity;
    directions: VcDirections[] | null;
    routingTableCopy: number | null;
    routerState: RouterStateView | null;
    progressLogEnabled: boolean | null;
    creditCounters: CreditCounterModel[];
    senders: SenderChannelModel[];
    receivers: ReceiverChannelModel[];
    edges: EdgeModel[];
    vcs: string[];
}

export interface ChipModel {
    id: string;
    chipId: number;
    path: string;
    mesh: MeshModel;
    row: number;
    column: number;
    hostRank: number | null;
    ownerRankNumber: number | null;
    hostName: string | null;
    physicalChipId: number | null;
    asicId: string | null;
    zPortRole: ZPortRole | null;
    localSync: { masterPath: string; numRouters: number } | null;
    routing: ChipRoutingAnalysis | null;
    routers: RouterModel[];
    routersByDirection: Map<string, RouterModel[]>;
}

export interface MeshModel {
    id: string;
    meshId: number;
    path: string;
    rows: number;
    columns: number;
    torus: MeshTorus;
    counterCreditVcs: Set<string>;
    chips: ChipModel[];
    chipGrid: (ChipModel | null)[][];
}

export interface LinkModel {
    ends: [RouterModel, RouterModel | null];
    endPaths: [string, string];
    wrap: boolean;
    crossRank: boolean;
    check: LinkCheck;
}

export interface DiscoverySkippedRouter {
    asicId: string;
    core: CoreCoordinates;
    reason: string;
    rankNumber: number;
    router: RouterModel | null;
}

export interface ModelFinding extends FindingRecord {
    rankNumber: number;
}

export interface ModelCoverage {
    routers: number;
    routersComplete: number;
    routersPartial: number;
    routersNotRead: number;
    regions: number;
    regionsUnread: number;
}

export interface CaptureModel {
    capture: {
        id: string;
        clusterId: string | null;
        startedAt: string;
        finishedAt: string;
        numRounds: number;
        roundIntervalMs: number;
    };
    build: {
        gitSha: string;
        gitShaShort: string;
        gitDirty: boolean;
        version: string;
        buildType: string;
    };
    decodeGitSha: string;
    fabric: {
        config: FabricConfig;
        topology: Topology;
        packetHeader: string;
        headerBytes: number;
        slotBytes: number;
        maxPayloadBytes: number;
    };
    worldSize: number;
    hostNames: string[];
    ranks: LoadedRank[];
    missingRankNumbers: number[];
    loadWarnings: string[];
    meshes: Map<string, MeshModel>;
    chipsByPath: Map<string, ChipModel>;
    routersByPath: Map<string, RouterModel>;
    links: LinkModel[];
    linkByRouterPath: Map<string, LinkModel>;
    coverage: ModelCoverage;
    discoverySkippedCores: DiscoverySkippedRouter[];
    findings: ModelFinding[];
    problems: string[];
}

export interface ShownPacketPath {
    label: string;
    routerPath: string;
    kind: "sender" | "receiver";
    path: PathNode[];
    onBack?: () => void;
}
