// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// Joins every loaded rank's DecodedFile into one model: meshes, chips placed by mesh_coord, routers by path, their
// channels, edges, fields and credit counters, and the links between routers. Each chip comes from the rank that
// describes it locally (its `local` block); a chip whose rank isn't loaded keeps its coordinates and has no routers.
//
// This is the only file that knows how a DecodedFile is laid out (`header`, `field_categories`, `manifest`, `decoded`).
// The views read the model's objects and decoded variant helpers rather than raw file paths.

/**
 * @typedef {import("./decoded_types.js").ArchAreas} ArchAreas
 * @typedef {import("./decoded_types.js").Chip} Chip
 * @typedef {import("./decoded_types.js").ChipAnalysis} ChipAnalysis
 * @typedef {import("./decoded_types.js").CreditCounterArray} CreditCounterArray
 * @typedef {import("./decoded_types.js").CreditTransportPlan} CreditTransportPlan
 * @typedef {import("./decoded_types.js").DecodedFile} DecodedFile
 * @typedef {import("./decoded_types.js").DecodedRouterData} DecodedRouterData
 * @typedef {import("./decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("./decoded_types.js").FieldCategory} FieldCategory
 * @typedef {import("./decoded_types.js").FieldsOwner} FieldsOwner
 * @typedef {import("./decoded_types.js").HeaderSlotsAnalysis} HeaderSlotsAnalysis
 * @typedef {import("./decoded_types.js").L1} L1
 * @typedef {import("./decoded_types.js").LocalChip} LocalChip
 * @typedef {import("./decoded_types.js").Mesh} Mesh
 * @typedef {import("./decoded_types.js").Router} Router
 * @typedef {import("./decoded_types.js").RouterActivity} RouterActivity
 * @typedef {import("./decoded_types.js").RouterVc} RouterVc
 * @typedef {import("./decoded_types.js").SenderChannel} SenderChannel
 * @typedef {import("./decoded_types.js").StreamReg} StreamReg
 *
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").ChannelPathRef} ChannelPathRef
 * @typedef {import("./model_types.js").ChipModel} ChipModel
 * @typedef {import("./model_types.js").CreditCounterModel} CreditCounterModel
 * @typedef {import("./model_types.js").CreditCounterOwner} CreditCounterOwner
 * @typedef {import("./model_types.js").DecodedElement} DecodedElement
 * @typedef {import("./model_types.js").DecodedRegion} DecodedRegion
 * @typedef {import("./model_types.js").DescribedDecodedFile} DescribedDecodedFile
 * @typedef {import("./model_types.js").DirectionCode} DirectionCode
 * @typedef {import("./model_types.js").DiscoverySkippedRouter} DiscoverySkippedRouter
 * @typedef {import("./model_types.js").EdgeModel} EdgeModel
 * @typedef {import("./model_types.js").FieldModel} FieldModel
 * @typedef {import("./model_types.js").FieldsByErisc} FieldsByErisc
 * @typedef {import("./model_types.js").L1RegionModel} L1RegionModel
 * @typedef {import("./model_types.js").LinkCheck} LinkCheck
 * @typedef {import("./model_types.js").LinkModel} LinkModel
 * @typedef {import("./model_types.js").LoadedCapture} LoadedCapture
 * @typedef {import("./model_types.js").LoadedRank} LoadedRank
 * @typedef {import("./model_types.js").MeshModel} MeshModel
 * @typedef {import("./model_types.js").ModelCoverage} ModelCoverage
 * @typedef {import("./model_types.js").PacketHeaderView} PacketHeaderView
 * @typedef {import("./model_types.js").ProducerModel} ProducerModel
 * @typedef {import("./model_types.js").ReadValue} ReadValue
 * @typedef {import("./model_types.js").ReceiverChannelModel} ReceiverChannelModel
 * @typedef {import("./model_types.js").RegionAnalysis} RegionAnalysis
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 * @typedef {import("./model_types.js").SenderChannelModel} SenderChannelModel
 * @typedef {import("./model_types.js").SlotHeaderModel} SlotHeaderModel
 * @typedef {import("./model_types.js").StreamCount} StreamCount
 * @typedef {import("./model_types.js").StreamRegRegionModel} StreamRegRegionModel
 */

/** @type {Record<DirectionCode, string>} */
export const DIRECTION_NAMES = { N: "North", E: "East", S: "South", W: "West", Z: "Z" };
/** @type {DirectionCode[]} */
const DIRECTION_ORDER = /** @type {DirectionCode[]} */ (Object.keys(DIRECTION_NAMES));

/** @type {Record<DirectionCode, Exclude<EthChanDirections, "count">>} */
export const DIRECTION_WORDS = { N: "north", E: "east", S: "south", W: "west", Z: "z" };

/** @type {Record<Exclude<EthChanDirections, "count">, DirectionCode>} */
const DIRECTION_LETTERS = { north: "N", east: "E", south: "S", west: "W", z: "Z" };

// Worst first: a chip takes the colour of the worst verdict among its routers.
/** @type {Record<RouterActivity, string>} */
export const VERDICT_DESCRIPTIONS = {
    stuck: "the loop runs, but a side can't make progress",
    not_looping: "the loop heartbeat didn't move",
    unknown: "too few reads to tell",
    looping: "the loop runs; no telemetry to tell running from stuck",
    running: "the loop and every telemetry heartbeat moved",
};
/** @type {RouterActivity[]} */
export const VERDICT_ORDER = /** @type {RouterActivity[]} */ (Object.keys(VERDICT_DESCRIPTIONS));

const NUMBERED_KEY_PATTERN = /^[a-z]+(\d+)$/;

// Whose sender channels each credit counter array's elements belong to, by the array's name.
/** @type {Record<CreditCounterArray, CreditCounterOwner>} */
const CREDIT_COUNTER_OWNERS = {
    to_sender_ack: "own_sender_channel",
    to_sender_completion: "own_sender_channel",
    receiver_ack: "peer_sender_channel",
    receiver_completion: "peer_sender_channel",
};
/** @type {CreditCounterArray[]} */
const CREDIT_COUNTER_NAMES = /** @type {CreditCounterArray[]} */ (Object.keys(CREDIT_COUNTER_OWNERS));

// ---------- DecodedRegion / ReadValue narrowing helpers ----------

/**
 * The full read's decoded ReadValue for an active region, or null when inactive, unread, or missing its full read.
 * @param {DecodedRegion | null | undefined} region
 * @returns {ReadValue | null}
 */
export function fullReadValue(region) {
    return region?.kind === "decoded_active" && region.full !== null ? region.full.value : null;
}

/**
 * @param {DecodedRegion | null | undefined} region
 * @returns {StreamCount | null}
 */
export function readStreamCount(region) {
    const value = fullReadValue(region);
    return value?.kind === "stream_count" ? value : null;
}

/**
 * @param {DecodedRegion | null | undefined} region
 * @returns {DecodedElement[]}
 */
export function readL1Elements(region) {
    const value = fullReadValue(region);
    return value?.kind === "l1_elements" ? value.elements : [];
}

/**
 * @template {Extract<DecodedElement, { kind: string }>["kind"]} K
 * @param {DecodedRegion | null | undefined} region
 * @param {K} kind
 * @returns {Extract<DecodedElement, { kind: K }> | null}
 */
export function readFirstL1Struct(region, kind) {
    const first = readL1Elements(region)[0];
    if (first && typeof first === "object" && first.kind === kind) {
        return /** @type {Extract<DecodedElement, { kind: K }>} */ (first);
    }
    return null;
}

/**
 * @param {DecodedRegion | null | undefined} region
 * @returns {string | null}
 */
function readFirstL1String(region) {
    const first = readL1Elements(region)[0];
    return typeof first === "string" ? first : null;
}

/**
 * Live downstream directions on `vc`, or null in 1D where `liveDirectionsByVc` is null.
 * @param {RouterModel} router
 * @param {string} vc
 * @returns {EthChanDirections[] | null}
 */
export function liveDirectionsOnVc(router, vc) {
    if (router.liveDirectionsByVc === null) return null;
    if (!Object.hasOwn(router.liveDirectionsByVc, vc)) return [];
    return router.liveDirectionsByVc[vc];
}

// ---------- Model construction ----------

/**
 * @param {LoadedCapture} loadedCapture
 * @returns {CaptureModel}
 */
export function buildCaptureModel(loadedCapture) {
    const first = loadedCapture.ranks[0].decoded;
    /** @type {string[]} */
    const problems = [];
    /** @type {Map<string, MeshModel>} */
    const meshes = new Map();
    /** @type {Map<string, ChipModel>} */
    const chipsByPath = new Map();
    /** @type {Map<string, RouterModel>} */
    const routersByPath = new Map();

    for (const rank of loadedCapture.ranks) {
        const { manifest, decoded, field_categories: fieldCategories } = rank.decoded;
        for (const meshData of manifest.meshes) {
            const meshId = `M${meshData.mesh_id}`;
            if (!meshes.has(meshId)) meshes.set(meshId, createMesh(meshId, meshData, manifest.fabric.credit_transport));
            const mesh = /** @type {MeshModel} */ (meshes.get(meshId));
            for (const chipData of meshData.chips) {
                const chipId = `C${chipData.chip_id}`;
                const chipPath = `${meshId}/${chipId}`;
                if (!chipsByPath.has(chipPath)) {
                    const chip = createChip(mesh, chipId, chipPath, chipData);
                    chipsByPath.set(chipPath, chip);
                    mesh.chips.push(chip);
                }
                const chip = /** @type {ChipModel} */ (chipsByPath.get(chipPath));
                if (!chipData.local) continue;
                if (chip.ownerRankNumber !== null) {
                    problems.push(`${chipPath} is local to both rank ${chip.ownerRankNumber} and rank ${rank.number}.`);
                    continue;
                }
                const chipAnalysis = decoded.chips[chipPath] ?? null;
                describeLocalChip(chip, chipData.local, chipAnalysis, rank);
                for (const routerData of chipData.local.routers) {
                    const direction = routerData.key.direction === "count" ? null : DIRECTION_LETTERS[routerData.key.direction];
                    const routerName = `${direction ?? "?"}${routerData.key.routing_plane}`;
                    const routerPath = `${chipPath}/${routerName}`;
                    const decodedRouter = decoded.routers[routerPath] ?? null;
                    const router = createRouter(
                        chip,
                        routerName,
                        routerPath,
                        direction,
                        routerData,
                        decodedRouter,
                        manifest.arch.l1_areas,
                        rank.number,
                        mesh,
                        fieldCategories,
                    );
                    chip.routers.push(router);
                    routersByPath.set(router.path, router);
                }
            }
        }
    }

    for (const mesh of meshes.values()) placeChips(mesh, problems);
    for (const chip of chipsByPath.values()) groupRoutersByDirection(chip);
    const { links, linkByRouterPath } = buildLinks(routersByPath);
    const { header, manifest } = first;
    const build = manifest.run.build;

    return {
        capture: {
            id: header.capture.capture_id,
            clusterId: header.capture.cluster_id,
            startedAt: header.capture.started_at,
            finishedAt: header.capture.finished_at,
            numRounds: header.capture.rounds.num_rounds,
            roundIntervalMs: header.capture.rounds.interval_ms,
        },
        build: {
            gitSha: build.git_sha,
            gitShaShort: build.git_sha_short,
            gitDirty: build.git_dirty,
            version: build.version,
            buildType: build.build_type,
        },
        decodeGitSha: header.decode.git_sha,
        fabric: {
            config: manifest.fabric.config.fabric_config,
            topology: manifest.fabric.topology,
            packetHeader: manifest.fabric.packet_header,
            headerBytes: manifest.fabric.packet_header_size_bytes,
            slotBytes: manifest.fabric.channel_buffer_size_bytes,
            maxPayloadBytes: manifest.fabric.max_payload_size_bytes,
        },
        worldSize: manifest.run.world_size,
        hostNames: [...new Set(loadedCapture.ranks.map((rank) => rank.decoded.manifest.run.host_name).filter(Boolean))],
        ranks: loadedCapture.ranks,
        missingRankNumbers: loadedCapture.missingRankNumbers,
        loadWarnings: loadedCapture.warnings,
        meshes,
        chipsByPath,
        routersByPath,
        links,
        linkByRouterPath,
        coverage: sumCoverage(loadedCapture.ranks),
        discoverySkippedCores: findDiscoverySkippedRouters(loadedCapture.ranks, chipsByPath),
        findings: loadedCapture.ranks.flatMap((rank) =>
            rank.decoded.decoded.findings.map((finding) => ({ ...finding, rankNumber: rank.number }))),
        problems,
    };
}

// What a decoded file says about itself, for the loader's checks before the model is built: its kind and version,
// and which rank of which capture it is. Accepts untrusted JSON before validation.
/**
 * @param {unknown} raw
 * @returns {DescribedDecodedFile}
 */
export function describeDecodedFile(raw) {
    if (!raw || typeof raw !== "object") {
        return { fileKind: null, decodedVersion: null, mpiRank: null, worldSize: null, captureId: null };
    }
    const decoded = /** @type {Partial<DecodedFile>} */ (raw);
    const header = decoded.header;
    const run = decoded.manifest?.run;
    return {
        fileKind: typeof header?.file_kind === "string" ? header.file_kind : null,
        decodedVersion: typeof header?.decoded_version === "number" ? header.decoded_version : null,
        mpiRank: typeof run?.mpi_rank === "number" ? run.mpi_rank : null,
        worldSize: typeof run?.world_size === "number" ? run.world_size : null,
        captureId: typeof header?.capture?.capture_id === "string" ? header.capture.capture_id : null,
    };
}

// The first ERISC's field `name` in a fields-by-ERISC object, or null when no ERISC has it.
/**
 * @param {FieldsByErisc | null | undefined} fieldsByErisc
 * @param {string} name
 * @returns {FieldModel | null}
 */
function findFirstField(fieldsByErisc, name) {
    for (const fields of Object.values(fieldsByErisc ?? {})) {
        const candidate = fields?.[name];
        if (candidate) return candidate;
    }
    return null;
}

/**
 * @param {FieldsByErisc} fieldsByErisc
 * @param {string} name
 * @returns {L1RegionModel | null}
 */
function findFirstL1Region(fieldsByErisc, name) {
    const field = findFirstField(fieldsByErisc, name);
    return field?.kind === "l1" ? field.region : null;
}

/**
 * @param {FieldsByErisc} fieldsByErisc
 * @param {string} name
 * @returns {StreamRegRegionModel | null}
 */
function findFirstStreamRegRegion(fieldsByErisc, name) {
    const field = findFirstField(fieldsByErisc, name);
    return field?.kind === "stream_reg" ? field.region : null;
}

// ---------- Meshes and chips ----------

/**
 * @param {CreditTransportPlan} creditTransport
 * @returns {Set<string>}
 */
function counterCreditVcsFromPlan(creditTransport) {
    /** @type {Set<string>} */
    const vcs = new Set();
    if (creditTransport.vc0_uses_counters) vcs.add("vc0");
    if (creditTransport.vc1_uses_counters) vcs.add("vc1");
    if (creditTransport.vc2_uses_counters) vcs.add("vc2");
    return vcs;
}

/**
 * @param {string} meshId
 * @param {Mesh} meshData
 * @param {CreditTransportPlan} creditTransport
 * @returns {MeshModel}
 */
function createMesh(meshId, meshData, creditTransport) {
    const [rows = 0, columns = 0] = meshData.shape;
    return {
        id: meshId,
        meshId: meshData.mesh_id,
        path: meshId,
        rows,
        columns,
        torus: meshData.torus,
        // Which VCs carry their sender credits in L1 counters, rather than stream registers.
        counterCreditVcs: counterCreditVcsFromPlan(creditTransport),
        chips: [],
        chipGrid: [],
    };
}

/**
 * @param {MeshModel} mesh
 * @param {string} chipId
 * @param {string} chipPath
 * @param {Chip} chipData
 * @returns {ChipModel}
 */
function createChip(mesh, chipId, chipPath, chipData) {
    const [row = 0, column = 0] = chipData.mesh_coord;
    return {
        id: chipId,
        chipId: chipData.chip_id,
        path: chipPath,
        mesh,
        row,
        column,
        hostRank: chipData.host_rank,
        // Filled from the rank that describes the chip locally, once it's loaded.
        ownerRankNumber: null,
        hostName: null,
        physicalChipId: null,
        asicId: null,
        zPortRole: null,
        localSync: null,
        routing: null,
        routers: [],
        routersByDirection: new Map(),
    };
}

/**
 * @param {ChipModel} chip
 * @param {LocalChip} local
 * @param {ChipAnalysis | null} chipAnalysis
 * @param {LoadedRank} rank
 */
function describeLocalChip(chip, local, chipAnalysis, rank) {
    chip.ownerRankNumber = rank.number;
    chip.hostName = rank.decoded.manifest.run.host_name;
    chip.physicalChipId = local.physical_chip_id;
    chip.asicId = local.asic_id;
    chip.zPortRole = local.z_port_role;
    chip.localSync = local.local_sync
        ? { masterPath: local.local_sync.master, numRouters: local.local_sync.num_routers }
        : null;
    chip.routing = chipAnalysis?.routing ?? null;
}

// ---------- Routers ----------

/**
 * @param {ChipModel} chip
 * @param {string} routerName
 * @param {string} routerPath
 * @param {DirectionCode | null} direction
 * @param {Router} data
 * @param {DecodedRouterData | null} decodedRouter
 * @param {ArchAreas} archAreas
 * @param {number} rankNumber
 * @param {MeshModel} mesh
 * @param {Record<FieldsOwner, Record<string, FieldCategory>>} fieldCategories
 * @returns {RouterModel}
 */
function createRouter(chip, routerName, routerPath, direction, data, decodedRouter, archAreas, rankNumber, mesh, fieldCategories) {
    const analysis = decodedRouter?.analysis ?? null;
    /** @type {Map<string, RegionAnalysis>} */
    const regionAnalyses = new Map();
    for (const handshake of decodedRouter?.handshakes ?? []) {
        regionAnalyses.set(`fields/erisc${handshake.erisc}/handshake`, handshake.analysis);
    }
    for (const timers of decodedRouter?.code_profiling_timers ?? []) {
        regionAnalyses.set(`fields/erisc${timers.erisc}/code_profiling`, timers.analysis);
    }

    /** @type {Record<string, L1RegionModel>} */
    const l1Areas = {};
    for (const [name, def] of Object.entries(archAreas)) {
        if (!def) continue;
        l1Areas[name] = {
            def,
            decoded: decodedRouter?.arch_areas[name] ?? null,
            analysis: name === "fabric_telemetry" && decodedRouter ? decodedRouter.telemetry : null,
        };
    }

    const fields = describeFieldsByErisc(data.fields, fieldCategories.router, "", decodedRouter, regionAnalyses);
    const progressLogField = findFirstField(fields, "channel_progress_log_enabled");
    const creditCounters = describeCreditCounters(data.credit_counters, decodedRouter);
    const senders = describeSenderChannels(data.vcs, fieldCategories.sender_channel, decodedRouter, regionAnalyses);
    const receivers = describeReceiverChannels(data.vcs, fieldCategories.receiver_channel, decodedRouter, regionAnalyses);
    const edges = describeEdges(data.vcs, fieldCategories.downstream_edge, decodedRouter, regionAnalyses);
    const vcFields = describeVcFields(data.vcs, fieldCategories.vc, decodedRouter, regionAnalyses);
    const vcs = [...new Set([...senders, ...receivers].map((channel) => channel.vc))].sort(compareNumbered);

    /** @type {RouterModel} */
    const router = {
        name: routerName,
        path: routerPath,
        chip,
        direction,
        plane: data.key.routing_plane,
        rankNumber,
        ethChannel: data.placement.eth_chan,
        logicalCore: data.placement.logical_core,
        virtualCore: data.placement.virtual_core,
        link: data.link.peer
            ? {
                peerPath: data.link.peer,
                wrap: data.link.wrap,
                // True when the peer chip belongs to another MPI rank, which may run on the same host
                // (PhysicalSystemDescriptor::is_cross_host_eth_link compares ranks).
                crossRank: data.link.cross_host,
                edgeCapability: data.link.edge_capability,
                dispatchLink: data.link.dispatch_link,
            }
            : null,
        numActiveEriscs: data.eriscs.length,
        eriscs: data.eriscs.map((facts, index) => ({ name: `erisc${index}`, facts })),
        liveDirectionsByVc: describeLiveDirectionsByVc(data.vcs),
        vcFields,
        fields,
        l1Areas,
        capture: analysis?.capture ?? null,
        captureStatus: analysis?.capture.status ?? "not_read",
        activity: analysis?.activity ?? null,
        verdict: analysis?.activity?.verdict ?? "unknown",
        directions: analysis?.directions ?? null,
        routingTableCopy: analysis?.routing_table?.copy ?? null,
        routerState: readFirstL1Struct(l1Areas.routing_table?.decoded, "router_state_view"),
        // Whether the router logs each channel's progress (TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG), so decode
        // can say which slots hold a packet.
        progressLogEnabled: progressLogField?.kind === "flag" ? progressLogField.value : null,
        creditCounters,
        senders,
        receivers,
        edges,
        vcs,
    };
    assignCredits(router, mesh);
    return router;
}

// The four L1 credit counter arrays, each with its values and whose sender channels index it.
/**
 * @param {Record<CreditCounterArray, L1>} counters
 * @param {DecodedRouterData | null} decodedRouter
 * @returns {CreditCounterModel[]}
 */
function describeCreditCounters(counters, decodedRouter) {
    return CREDIT_COUNTER_NAMES.map((name) => {
        const def = counters[name];
        const decoded = decodedRouter?.regions[`credit_counters/${name}`] ?? null;
        const elements = readL1Elements(decoded).filter(
            /** @returns {value is number} */ (value) => typeof value === "number",
        );
        return {
            name,
            address: def.address,
            active: def.active,
            elements,
            indexedBy: CREDIT_COUNTER_OWNERS[name],
        };
    });
}

// ---------- Channels and edges ----------

/**
 * Per-VC live downstream directions keyed by `vcN`, or null when no VC carries a downstream array (1D).
 * @param {RouterVc[]} vcs
 * @returns {Record<string, EthChanDirections[]> | null}
 */
function describeLiveDirectionsByVc(vcs) {
    /** @type {Record<string, EthChanDirections[]>} */
    const byVc = {};
    let any = false;
    for (let vcIndex = 0; vcIndex < vcs.length; vcIndex++) {
        const directions = vcs[vcIndex].live_downstreams;
        if (directions === null) continue;
        byVc[`vc${vcIndex}`] = directions;
        any = true;
    }
    return any ? byVc : null;
}

/**
 * Per-VC fields keyed by `vcN`.
 * @param {RouterVc[]} vcs
 * @param {Record<string, FieldCategory>} categories
 * @param {DecodedRouterData | null} decodedRouter
 * @param {Map<string, RegionAnalysis>} regionAnalyses
 * @returns {Record<string, FieldsByErisc>}
 */
function describeVcFields(vcs, categories, decodedRouter, regionAnalyses) {
    /** @type {Record<string, FieldsByErisc>} */
    const byVc = {};
    for (let vcIndex = 0; vcIndex < vcs.length; vcIndex++) {
        const vc = `vc${vcIndex}`;
        byVc[vc] = describeFieldsByErisc(vcs[vcIndex].fields, categories, `vcs/${vc}`, decodedRouter, regionAnalyses);
    }
    return byVc;
}

// Every sender channel, in VC then channel order: the order of the router's compact index.
/**
 * @param {RouterVc[]} vcs
 * @param {Record<string, FieldCategory>} categories
 * @param {DecodedRouterData | null} decodedRouter
 * @param {Map<string, RegionAnalysis>} regionAnalyses
 * @returns {SenderChannelModel[]}
 */
function describeSenderChannels(vcs, categories, decodedRouter, regionAnalyses) {
    /** @type {SenderChannelModel[]} */
    const channels = [];
    for (let vcIndex = 0; vcIndex < vcs.length; vcIndex++) {
        const vc = `vc${vcIndex}`;
        const vcData = vcs[vcIndex];
        const vcFirstLevelAck = vcData.fields.some((eriscFields) => eriscFields.first_level_ack === true);
        for (let chIndex = 0; chIndex < vcData.senders.length; chIndex++) {
            const data = vcData.senders[chIndex];
            const name = `ch${chIndex}`;
            const channelPath = `vcs/${vc}/senders/${name}`;
            const ringBufferPath = `${channelPath}/ring_buffer`;
            const ringBuffer = data.ring_buffer
                ? { def: data.ring_buffer, decoded: decodedRouter?.regions[ringBufferPath] ?? null, analysis: null }
                : null;
            const fields = describeFieldsByErisc(data.fields, categories, channelPath, decodedRouter, regionAnalyses);
            const isInjectionField = findFirstField(fields, "is_injection_channel");
            channels.push({
                kind: "sender",
                vc,
                name,
                compactIndex: channels.length,
                status: data.status,
                servicedBy: data.serviced_by_eriscs.map((erisc) => `erisc${erisc}`),
                ringBuffer,
                slotHeaders: describeSlotHeaders(ringBuffer?.decoded ?? null, decodedRouter?.header_slots[ringBufferPath] ?? null),
                fields,
                producer: describeProducer(data.producer),
                isInjection: isInjectionField?.kind === "flag" && isInjectionField.value === true,
                firstLevelAck: vcFirstLevelAck,
                freeSlots: readStreamCount(findFirstStreamRegRegion(fields, "free_slots")?.decoded),
                connection: readFirstL1String(findFirstL1Region(fields, "connection")?.decoded),
                connectionInfo: readFirstL1Struct(findFirstL1Region(fields, "conn_info")?.decoded, "edm_channel_worker_location_info"),
                producerCursor: readFirstL1Struct(findFirstL1Region(fields, "buffer_index_sem")?.decoded, "sender_channel_producer_cursor"),
                slots: decodedRouter?.sender_channel_analyses[vcIndex]?.[chIndex]?.slots ?? null,
                uncreditedAtPeer: decodedRouter?.sender_channel_analyses[vcIndex]?.[chIndex]?.uncredited_at_peer ?? null,
                credits: [],
            });
        }
    }
    return channels;
}

/**
 * @param {RouterVc[]} vcs
 * @param {Record<string, FieldCategory>} categories
 * @param {DecodedRouterData | null} decodedRouter
 * @param {Map<string, RegionAnalysis>} regionAnalyses
 * @returns {ReceiverChannelModel[]}
 */
function describeReceiverChannels(vcs, categories, decodedRouter, regionAnalyses) {
    /** @type {ReceiverChannelModel[]} */
    const channels = [];
    for (let vcIndex = 0; vcIndex < vcs.length; vcIndex++) {
        const vc = `vc${vcIndex}`;
        const vcData = vcs[vcIndex];
        for (let chIndex = 0; chIndex < vcData.receivers.length; chIndex++) {
            const data = vcData.receivers[chIndex];
            const name = `ch${chIndex}`;
            const channelPath = `vcs/${vc}/receivers/${name}`;
            const ringBufferPath = `${channelPath}/ring_buffer`;
            const ringBuffer = data.ring_buffer
                ? { def: data.ring_buffer, decoded: decodedRouter?.regions[ringBufferPath] ?? null, analysis: null }
                : null;
            const fields = describeFieldsByErisc(data.fields, categories, channelPath, decodedRouter, regionAnalyses);
            const groupSizeField = findFirstField(fields, "completion_group_size");
            const forwardingDisabled = data.serviced_by_eriscs.some(
                (erisc) => vcData.fields[erisc]?.forwarding_disabled === true,
            );
            channels.push({
                kind: "receiver",
                vc,
                name,
                compactIndex: channels.length,
                status: data.status,
                servicedBy: data.serviced_by_eriscs.map((erisc) => `erisc${erisc}`),
                ringBuffer,
                slotHeaders: describeSlotHeaders(ringBuffer?.decoded ?? null, decodedRouter?.header_slots[ringBufferPath] ?? null),
                fields,
                forwardsOnVcs: [...new Set(data.forwards_on_vc.filter(/** @returns {v is number} */ (v) => v !== null))].map((v) => `vc${v}`),
                packetsSent: readStreamCount(findFirstStreamRegRegion(fields, "pkts_sent")?.decoded),
                completionGroupSize: groupSizeField?.kind === "number" ? groupSizeField.value : null,
                forwardingDisabled,
                slots: decodedRouter?.receiver_channel_analyses[vcIndex]?.[chIndex]?.slots ?? null,
            });
        }
    }
    return channels;
}

// Each slot of a decoded ring buffer, in slot order: { header, path } for a slot a packet was written to, null for one
// never written. Returns null when the ring buffer's headers were not decoded (unread, inactive, or missing full read).
/**
 * @param {DecodedRegion | null} decodedRegion
 * @param {HeaderSlotsAnalysis | null} slotsAnalysis
 * @returns {(SlotHeaderModel | null)[] | null}
 */
export function describeSlotHeaders(decodedRegion, slotsAnalysis) {
    const value = fullReadValue(decodedRegion);
    if (value?.kind !== "l1_elements") return null;
    const headers = value.elements.filter(
        /** @returns {element is PacketHeaderView} */
        (element) => typeof element === "object" && element !== null && element.kind === "packet_header_view",
    );
    if (headers.length === 0 && value.elements.length > 0) return null;
    const slots = slotsAnalysis?.slots ?? [];
    return headers.map((header, index) => {
        const slot = slots[index];
        const written = slot ? slot.written : true;
        return written ? { header, path: slot?.path ?? null } : null;
    });
}

// What feeds a sender channel: { kind: "worker" | "tensix_mux" | "sibling_router", routerPath }, or null.
/**
 * @param {SenderChannel["producer"]} producer
 * @returns {ProducerModel | null}
 */
function describeProducer(producer) {
    if (producer === null) return null;
    if (typeof producer === "string") return { kind: producer, routerPath: null };
    return { kind: producer.kind, routerPath: producer.router };
}

// A sender channel's credits come back in its compact index's element of the to_sender arrays, on a VC whose credits
// are L1 counters: completions always, acks when an ERISC takes the VC's packets at first-level ack.
/**
 * @param {RouterModel} router
 * @param {MeshModel} mesh
 */
function assignCredits(router, mesh) {
    const counterNames = new Set(router.creditCounters.filter((counter) => counter.active).map((counter) => counter.name));
    for (const channel of router.senders) {
        if (!mesh.counterCreditVcs.has(channel.vc)) continue;
        if (counterNames.has("to_sender_completion")) {
            channel.credits.push({ name: "completed", array: "to_sender_completion", index: channel.compactIndex });
        }
        if (channel.firstLevelAck && counterNames.has("to_sender_ack")) {
            channel.credits.push({ name: "acked", array: "to_sender_ack", index: channel.compactIndex });
        }
    }
}

// Each downstream edge, by VC then edge: the sibling sender channel it forwards into, and its fields.
/**
 * @param {RouterVc[]} vcs
 * @param {Record<string, FieldCategory>} categories
 * @param {DecodedRouterData | null} decodedRouter
 * @param {Map<string, RegionAnalysis>} regionAnalyses
 * @returns {EdgeModel[]}
 */
function describeEdges(vcs, categories, decodedRouter, regionAnalyses) {
    /** @type {EdgeModel[]} */
    const edges = [];
    for (let vcIndex = 0; vcIndex < vcs.length; vcIndex++) {
        const vc = `vc${vcIndex}`;
        for (const data of vcs[vcIndex].intra_chip_downstream_edges) {
            const name = `edge${data.number}`;
            const edgePath = `vcs/${vc}/intra_chip_downstream_edges/${name}`;
            const fields = describeFieldsByErisc(data.fields, categories, edgePath, decodedRouter, regionAnalyses);
            edges.push({
                name,
                vc,
                downstream: describeChannelPath(data.downstream_channel),
                throughTensixMux: data.through_tensix_mux,
                fields,
                freeSlots: readStreamCount(findFirstStreamRegRegion(fields, "free_slots")?.decoded),
            });
        }
    }
    return edges;
}

// A channel path such as "M0/C0/S1/vcs/vc0/senders/ch1": its router's path, its VC and its channel.
/**
 * @param {string} channelPath
 * @returns {ChannelPathRef}
 */
function describeChannelPath(channelPath) {
    const [routerPath, rest = ""] = channelPath.split("/vcs/");
    const [vc = null, , name = null] = rest.split("/");
    return { routerPath: routerPath || null, vc, name, path: channelPath };
}

// ---------- Fields ----------

// { erisc0: { name: field } } for an array of per-ERISC fields blocks, joining any L1 / stream_reg member with its
// decoded value from decodedRouter.regions and any per-region analysis. A field the builder didn't allocate stays null.
/**
 * @param {object[]} fieldsByErisc
 * @param {Record<string, FieldCategory>} categories
 * @param {string} ownerPath
 * @param {DecodedRouterData | null} decodedRouter
 * @param {Map<string, RegionAnalysis>} regionAnalyses
 * @returns {FieldsByErisc}
 */
function describeFieldsByErisc(fieldsByErisc, categories, ownerPath, decodedRouter, regionAnalyses) {
    /** @type {FieldsByErisc} */
    const described = {};
    for (let eriscIndex = 0; eriscIndex < fieldsByErisc.length; eriscIndex++) {
        const eriscKey = `erisc${eriscIndex}`;
        /** @type {Record<string, FieldModel | null>} */
        const eriscFields = {};
        for (const [name, value] of Object.entries(fieldsByErisc[eriscIndex])) {
            const regionPath = ownerPath ? `${ownerPath}/fields/${eriscKey}/${name}` : `fields/${eriscKey}/${name}`;
            eriscFields[name] = describeField(
                name,
                value,
                categories[name] ?? null,
                decodedRouter?.regions[regionPath] ?? null,
                regionAnalyses.get(regionPath) ?? null,
            );
        }
        described[eriscKey] = eriscFields;
    }
    return described;
}

/**
 * @param {string} name
 * @param {unknown} value
 * @param {FieldCategory | null} category
 * @param {DecodedRegion | null} decoded
 * @param {RegionAnalysis | null} analysis
 * @returns {FieldModel | null}
 */
function describeField(name, value, category, decoded, analysis) {
    if (value === null || value === undefined) return null;
    if (typeof value === "boolean") return { name, category, kind: "flag", value };
    if (typeof value === "number") return { name, category, kind: "number", value };
    if (typeof value === "string") return { name, category, kind: "name", value };
    if (typeof value === "object") {
        if ("stream_id" in value && "read_mask" in value) {
            return {
                name,
                category,
                kind: "stream_reg",
                region: { def: /** @type {StreamReg} */ (value), decoded, analysis: null },
            };
        }
        if ("address" in value && "num_elements" in value) {
            return {
                name,
                category,
                kind: "l1",
                region: { def: /** @type {L1} */ (value), decoded, analysis },
            };
        }
    }
    return { name, category, kind: "name", value: String(value) };
}

// ---------- Placing, ordering and linking ----------

// Puts each chip in its mesh's grid by mesh_coord, row by row.
/**
 * @param {MeshModel} mesh
 * @param {string[]} problems
 */
function placeChips(mesh, problems) {
    mesh.chipGrid = Array.from({ length: mesh.rows }, () => new Array(mesh.columns).fill(null));
    for (const chip of mesh.chips) {
        if (chip.row < 0 || chip.row >= mesh.rows || chip.column < 0 || chip.column >= mesh.columns) {
            problems.push(`${chip.path} has mesh_coord [${chip.row}, ${chip.column}], outside its ${mesh.rows}×${mesh.columns} mesh.`);
        } else if (mesh.chipGrid[chip.row][chip.column]) {
            const existing = /** @type {ChipModel} */ (mesh.chipGrid[chip.row][chip.column]);
            problems.push(`${chip.path} and ${existing.path} share mesh_coord [${chip.row}, ${chip.column}].`);
        } else {
            mesh.chipGrid[chip.row][chip.column] = chip;
        }
    }
    mesh.chips.sort((first, second) => first.row - second.row || first.column - second.column);
}

/** @param {ChipModel} chip */
function groupRoutersByDirection(chip) {
    chip.routers.sort((first, second) =>
        directionRank(first.direction) - directionRank(second.direction) ||
        first.plane - second.plane ||
        first.name.localeCompare(second.name));
    for (const router of chip.routers) {
        const direction = router.direction ?? "?";
        let list = chip.routersByDirection.get(direction);
        if (!list) {
            list = [];
            chip.routersByDirection.set(direction, list);
        }
        list.push(router);
    }
}

/** @param {DirectionCode | null} direction @returns {number} */
function directionRank(direction) {
    if (direction === null) return DIRECTION_ORDER.length;
    const index = DIRECTION_ORDER.indexOf(direction);
    return index === -1 ? DIRECTION_ORDER.length : index;
}

// Keys such as vc2 and ch10, by the number at their end, so ch10 comes after ch2; then by name.
/** @param {string} first @param {string} second @returns {number} */
function compareNumbered(first, second) {
    const firstNumber = Number(NUMBERED_KEY_PATTERN.exec(first)?.[1] ?? NaN);
    const secondNumber = Number(NUMBERED_KEY_PATTERN.exec(second)?.[1] ?? NaN);
    if (!Number.isNaN(firstNumber) && !Number.isNaN(secondNumber) && firstNumber !== secondNumber) return firstNumber - secondNumber;
    return first.localeCompare(second);
}

// One link per pair of routers, from each router's peer. `check` says what both ends agree on:
//   both_ends        each end names the other as its peer
//   ends_disagree    the peer is loaded and names a different router, or none
//   peer_not_loaded  the peer is on a rank that isn't loaded
/**
 * @param {Map<string, RouterModel>} routersByPath
 * @returns {{ links: LinkModel[], linkByRouterPath: Map<string, LinkModel> }}
 */
function buildLinks(routersByPath) {
    /** @type {LinkModel[]} */
    const links = [];
    /** @type {Map<string, LinkModel>} */
    const linkByRouterPath = new Map();
    for (const router of routersByPath.values()) {
        const routerLink = router.link;
        if (!routerLink || !routerLink.peerPath || linkByRouterPath.has(router.path)) continue;
        const peerPath = routerLink.peerPath;
        const peer = routersByPath.get(peerPath) ?? null;
        /** @type {LinkCheck} */
        let check = "both_ends";
        if (!peer) check = "peer_not_loaded";
        else if (peer.link?.peerPath !== router.path) check = "ends_disagree";
        /** @type {LinkModel} */
        const link = {
            ends: [router, peer],
            endPaths: [router.path, peerPath],
            wrap: routerLink.wrap,
            crossRank: routerLink.crossRank,
            check,
        };
        links.push(link);
        linkByRouterPath.set(router.path, link);
        if (check === "both_ends") linkByRouterPath.set(peerPath, link);
    }
    return { links, linkByRouterPath };
}

// Every rank's discovery_skipped_cores, each with the router at that core when there is one. UMD's discovery skips a
// core whose Ethernet heartbeat doesn't advance; the capture still reads a router on it, so it can be complete.
/**
 * @param {LoadedRank[]} ranks
 * @param {Map<string, ChipModel>} chipsByPath
 * @returns {DiscoverySkippedRouter[]}
 */
function findDiscoverySkippedRouters(ranks, chipsByPath) {
    /** @type {Map<string, RouterModel>} */
    const routersByCore = new Map();
    for (const chip of chipsByPath.values()) {
        for (const router of chip.routers) {
            routersByCore.set(`${chip.asicId}/${router.virtualCore.x},${router.virtualCore.y}`, router);
        }
    }
    return ranks.flatMap((rank) => rank.decoded.header.capture.discovery_skipped_cores.map((skipped) => ({
        asicId: skipped.asic_id,
        core: skipped.core,
        reason: skipped.reason,
        rankNumber: rank.number,
        router: routersByCore.get(`${skipped.asic_id}/${skipped.core.x},${skipped.core.y}`) ?? null,
    })));
}

// Every rank's coverage, added up.
/**
 * @param {LoadedRank[]} ranks
 * @returns {ModelCoverage}
 */
function sumCoverage(ranks) {
    /** @type {ModelCoverage} */
    const total = { routers: 0, routersComplete: 0, routersPartial: 0, routersNotRead: 0, regions: 0, regionsUnread: 0 };
    for (const rank of ranks) {
        const coverage = rank.decoded.header.coverage;
        total.routers += coverage.num_routers;
        total.routersComplete += coverage.num_routers_complete;
        total.routersPartial += coverage.num_routers_partial;
        total.routersNotRead += coverage.num_routers_not_read;
        total.regions += coverage.num_regions;
        total.regionsUnread += coverage.num_regions_unread;
    }
    return total;
}
