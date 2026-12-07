// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Joins every loaded rank's decoded file into one model: meshes, chips placed by mesh_coord, routers by path, their
// channels, edges, fields and credit counters, and the links between routers. Each chip comes from the rank that
// describes it locally (its `local` block); a chip whose rank isn't loaded keeps its coordinates and has no routers.
//
// This is the only file that knows how a decoded file is laid out. The views read the model's objects, never the
// file's keys, so a change to the file's layout is a change here. What decode writes as a value, a region's `decoded`
// and a router's analysis, is passed through as decode writes it (see decode's docs/INTERPRET.md and docs/ANALYSES.md).

export const DIRECTION_NAMES = { N: "North", E: "East", S: "South", W: "West", Z: "Z" };
const DIRECTION_ORDER = Object.keys(DIRECTION_NAMES);
const ROUTER_NAME_PATTERN = /^([NESWZ])(\d+)$/;
const NUMBERED_KEY_PATTERN = /^[a-z]+(\d+)$/;
// Whose sender channels each credit counter array's elements belong to, by the array's name.
const CREDIT_COUNTER_OWNERS = {
    to_sender_ack: "own_sender_channel",
    to_sender_completion: "own_sender_channel",
    receiver_ack: "peer_sender_channel",
    receiver_completion: "peer_sender_channel",
};

export function buildCaptureModel(loadedCapture) {
    const first = loadedCapture.ranks[0].decoded;
    const problems = [];
    const meshes = new Map();
    const chipsByPath = new Map();
    const routersByPath = new Map();

    for (const rank of loadedCapture.ranks) {
        const fieldCategories = rank.decoded.field_categories ?? {};
        for (const [meshId, meshData] of Object.entries(rank.decoded.meshes ?? {})) {
            if (!meshes.has(meshId)) meshes.set(meshId, createMesh(meshId, meshData));
            const mesh = meshes.get(meshId);
            for (const [chipId, chipData] of Object.entries(meshData.chips ?? {})) {
                const chipPath = `${meshId}/${chipId}`;
                if (!chipsByPath.has(chipPath)) {
                    const chip = createChip(mesh, chipId, chipPath, chipData);
                    chipsByPath.set(chipPath, chip);
                    mesh.chips.push(chip);
                }
                const chip = chipsByPath.get(chipPath);
                if (!chipData.local) continue;
                if (chip.ownerRankNumber !== null) {
                    problems.push(`${chipPath} is local to both rank ${chip.ownerRankNumber} and rank ${rank.number}.`);
                    continue;
                }
                describeLocalChip(chip, chipData, rank);
                for (const [routerName, routerData] of Object.entries(chipData.local.routers ?? {})) {
                    const router = createRouter(chip, routerName, routerData, rank.number, mesh, fieldCategories);
                    chip.routers.push(router);
                    routersByPath.set(router.path, router);
                }
            }
        }
    }

    for (const mesh of meshes.values()) placeChips(mesh, problems);
    for (const chip of chipsByPath.values()) groupRoutersByDirection(chip);
    const { links, linkByRouterPath } = buildLinks(routersByPath);
    const build = first.run?.build ?? {};

    return {
        capture: {
            id: first.capture?.capture_id ?? null,
            clusterId: first.capture?.cluster_id ?? null,
            startedAt: first.capture?.started_at ?? null,
            finishedAt: first.capture?.finished_at ?? null,
            numRounds: first.capture?.rounds?.num_rounds ?? null,
            roundIntervalMs: first.capture?.rounds?.interval_ms ?? null,
        },
        build: {
            gitSha: build.git_sha ?? null,
            gitShaShort: build.git_sha_short ?? null,
            gitDirty: Boolean(build.git_dirty),
            version: build.version ?? null,
            buildType: build.build_type ?? null,
        },
        decodeGitSha: first.decode?.git_sha ?? null,
        fabric: {
            config: first.fabric?.config?.fabric_config ?? null,
            topology: first.fabric?.topology ?? null,
            packetHeader: first.fabric?.packet_header ?? null,
            headerBytes: first.fabric?.packet_header_size_bytes ?? null,
            slotBytes: first.fabric?.channel_buffer_size_bytes ?? null,
            maxPayloadBytes: first.fabric?.max_payload_size_bytes ?? null,
        },
        fieldCategoryOrder: first.vocabulary?.field_category ?? [],
        verdictOrder: first.analysis?.vocabulary?.router_activity ?? null,
        severityOrder: first.analysis?.vocabulary?.finding_severity ?? null,
        worldSize: first.run?.world_size ?? loadedCapture.ranks.length,
        hostNames: [...new Set(loadedCapture.ranks.map((rank) => rank.decoded.run?.host_name).filter(Boolean))],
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
            (rank.decoded.analysis?.findings ?? []).map((finding) => ({ ...finding, rankNumber: rank.number }))),
        problems,
    };
}

// What a decoded file says about itself, for the loader's checks before the model is built: its kind and version,
// which rank of which capture it is, and the .bin decode read.
export function describeDecodedFile(decoded) {
    return {
        fileKind: decoded?.file_kind ?? null,
        decodedVersion: decoded?.decoded_version ?? null,
        mpiRank: decoded?.run?.mpi_rank ?? null,
        worldSize: decoded?.run?.world_size ?? null,
        captureId: decoded?.capture?.capture_id ?? null,
        bin: decoded?.inputs?.bin ? { file: decoded.inputs.bin.file, sizeBytes: decoded.inputs.bin.size_bytes } : null,
    };
}

// The first ERISC's field `name` in a fields-by-ERISC object, or null when no ERISC has it.
export function findFirstField(fieldsByErisc, name) {
    for (const fields of Object.values(fieldsByErisc ?? {})) if (fields?.[name]) return fields[name];
    return null;
}

// ---------- Meshes and chips ----------

function createMesh(meshId, meshData) {
    const [rows, columns] = meshData.shape;
    return {
        id: meshId,
        path: meshId,
        rows,
        columns,
        torus: meshData.torus ?? {},
        // Which VCs carry their sender credits in L1 counters, rather than stream registers.
        counterCreditVcs: new Set(Object.entries(meshData.credit_transport ?? {})
            .filter(([, transport]) => transport?.backing === "l1_counter").map(([vc]) => vc)),
        chips: [],
        chipGrid: [],
    };
}

function createChip(mesh, chipId, chipPath, chipData) {
    const [row, column] = chipData.mesh_coord;
    return {
        id: chipId,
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

function describeLocalChip(chip, chipData, rank) {
    const local = chipData.local;
    chip.ownerRankNumber = rank.number;
    chip.hostName = rank.decoded.run?.host_name ?? null;
    chip.physicalChipId = local.physical_chip_id ?? null;
    chip.asicId = local.asic_id ?? null;
    chip.zPortRole = local.z_port_role ?? null;
    chip.localSync = local.local_sync
        ? { masterPath: local.local_sync.master ?? null, numRouters: local.local_sync.num_routers ?? 0 }
        : null;
    // Decode's analysis: the chip's routing table copies (decode's docs/ANALYSES.md).
    chip.routing = chipData.analysis?.routing ?? null;
}

// ---------- Routers ----------

function createRouter(chip, routerName, data, rankNumber, mesh, fieldCategories) {
    const nameMatch = ROUTER_NAME_PATTERN.exec(routerName);
    const placement = data.placement ?? {};
    const analysis = data.analysis ?? {};
    const router = {
        name: routerName,
        path: `${chip.path}/${routerName}`,
        chip,
        direction: nameMatch?.[1] ?? null,
        plane: nameMatch ? Number(nameMatch[2]) : null,
        rankNumber,
        ethChannel: placement.eth_chan ?? null,
        logicalCore: placement.logical_core ?? null,
        virtualCore: placement.virtual_core ?? null,
        link: data.link?.peer
            ? {
                peerPath: data.link.peer,
                wrap: Boolean(data.link.wrap),
                // True when the peer chip belongs to another MPI rank, which may run on the same host
                // (PhysicalSystemDescriptor::is_cross_host_eth_link compares ranks).
                crossRank: Boolean(data.link.cross_host),
                edgeCapability: data.link.edge_capability ?? null,
                dispatchLink: Boolean(data.link.dispatch_link),
            }
            : null,
        numActiveEriscs: data.shape?.num_active_eriscs ?? null,
        // What the decoded file records for each ERISC the kernel runs on, under the file's own key names.
        eriscs: Object.entries(data.eriscs ?? {}).map(([name, facts]) => ({ name, facts: facts ?? {} })),
        // In 1D, null: a packet's route only says whether to forward, to the one downstream. Otherwise each VC's live
        // directions by name, such as { vc0: ["east", "north"] }.
        liveDirectionsByVc: data.live_downstreams ?? null,
        fields: describeFieldsByErisc(data.fields, fieldCategories.router),
        // Every L1 area each router core has its own copy of, such as heartbeat and routing_table, as regions.
        l1Areas: data.l1_areas ?? {},
        // Decode's analysis (decode's docs/ANALYSES.md).
        capture: analysis.capture ?? null,
        captureStatus: analysis.capture?.status ?? "unknown",
        activity: analysis.activity ?? null,
        verdict: analysis.activity?.verdict ?? "unknown",
        directions: analysis.directions ?? null,
        routingTableCopy: analysis.routing_table?.copy ?? null,
    };
    router.creditCounters = describeCreditCounters(data.credit_counters);
    router.senders = describeChannels(data.channels?.senders, "sender", fieldCategories.sender_channel);
    router.receivers = describeChannels(data.channels?.receivers, "receiver", fieldCategories.receiver_channel);
    assignCredits(router, mesh);
    router.edges = describeEdges(data.intra_chip_downstream_edges, fieldCategories.downstream_edge);
    router.vcs = [...new Set([...router.senders, ...router.receivers].map((channel) => channel.vc))].sort(compareNumbered);
    return router;
}

// The four L1 credit counter arrays, each with its values and whose sender channels index it.
function describeCreditCounters(counters) {
    return Object.entries(counters ?? {}).map(([name, region]) => ({
        name,
        address: region?.address ?? null,
        active: region?.active !== false,
        elements: region?.decoded?.elements ?? [],
        indexedBy: CREDIT_COUNTER_OWNERS[name] ?? null,
    }));
}

// ---------- Channels and edges ----------

// Every channel of one kind, in VC then channel order: the order of the router's compact index.
function describeChannels(channelsByVc, kind, categories) {
    const channels = [];
    for (const vc of Object.keys(channelsByVc ?? {}).sort(compareNumbered)) {
        for (const name of Object.keys(channelsByVc[vc] ?? {}).sort(compareNumbered)) {
            const data = channelsByVc[vc][name] ?? {};
            const fields = describeFieldsByErisc(data.fields, categories);
            const channel = {
                kind,
                vc,
                name,
                compactIndex: channels.length,
                status: data.status ?? "unknown",
                servicedBy: (data.serviced_by_eriscs ?? []).map((erisc) => `erisc${erisc}`),
                ringBuffer: data.ring_buffer ?? null,
                slotHeaders: describeSlotHeaders(data.ring_buffer),
                fields,
            };
            if (kind === "sender") {
                Object.assign(channel, {
                    producer: describeProducer(data.producer),
                    isInjection: findFirstField(fields, "is_injection_channel")?.value === true,
                    firstLevelAck: Object.values(fields).some((byName) => byName?.first_level_ack?.value === true),
                    freeSlots: findFirstField(fields, "free_slots")?.region?.decoded ?? null,
                    connection: findFirstField(fields, "connection")?.region?.decoded?.value ?? null,
                    connectionInfo: findFirstField(fields, "conn_info")?.region?.decoded?.value ?? null,
                    producerCursor: findFirstField(fields, "buffer_index_sem")?.region?.decoded?.value ?? null,
                    uncreditedAtPeer: data.analysis?.uncredited_at_peer ?? null,
                    credits: [],
                });
            } else {
                Object.assign(channel, {
                    forwardsOnVcs: [...new Set(Object.values(data.forwards_on_vc ?? {}))].map((vc) => `vc${vc}`),
                    packetsSent: findFirstField(fields, "pkts_sent")?.region?.decoded ?? null,
                    completionGroupSize: findFirstField(fields, "completion_group_size")?.value ?? null,
                    forwardingDisabled: Object.values(fields).some((byName) => byName?.forwarding_disabled?.value === true),
                });
            }
            channels.push(channel);
        }
    }
    return channels;
}

// Each slot of a ring buffer, in slot order: { header, path } for a slot a packet was written to, null for one never
// written. The header is the slot's decoded value; whether it was written and its path are the ring buffer's analysis.
function describeSlotHeaders(ringBuffer) {
    const headers = ringBuffer?.decoded?.elements ?? [];
    const slots = ringBuffer?.analysis?.slots ?? [];
    return headers.map((header, index) => {
        const slot = slots[index];
        const written = slot ? slot.written : header !== null;
        return written ? { header, path: slot?.path ?? null } : null;
    });
}

// What feeds a sender channel: { kind: "worker" | "tensix_mux" | "sibling_router", routerPath }, or null.
function describeProducer(producer) {
    if (producer === null || producer === undefined) return null;
    if (typeof producer === "string") return { kind: producer, routerPath: null };
    return { kind: producer.kind ?? "unknown", routerPath: producer.router ?? null };
}

// A sender channel's credits come back in its compact index's element of the to_sender arrays, on a VC whose credits
// are L1 counters: completions always, acks when an ERISC takes the VC's packets at first-level ack.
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
function describeEdges(edgesByVc, categories) {
    const edges = [];
    for (const vc of Object.keys(edgesByVc ?? {}).sort(compareNumbered)) {
        for (const name of Object.keys(edgesByVc[vc] ?? {}).sort(compareNumbered)) {
            const data = edgesByVc[vc][name] ?? {};
            const fields = describeFieldsByErisc(data.fields, categories);
            edges.push({
                name,
                vc,
                downstream: describeChannelPath(data.downstream_channel),
                throughTensixMux: Boolean(data.through_tensix_mux),
                fields,
                freeSlots: findFirstField(fields, "free_slots")?.region?.decoded ?? null,
            });
        }
    }
    return edges;
}

// A channel path such as "M0/C0/S1/channels/senders/vc0/ch1": its router's path, its VC and its channel.
function describeChannelPath(channelPath) {
    const [routerPath, rest = ""] = (channelPath ?? "").split("/channels/");
    const [, vc = null, name = null] = rest.split("/");
    return { routerPath: routerPath || null, vc, name, path: channelPath ?? null };
}

// ---------- Fields ----------

// { erisc0: { name: field } } for a block of fields, each field described by describeField. A field the builder
// didn't allocate stays null.
function describeFieldsByErisc(fieldsByErisc, categories) {
    const described = {};
    for (const [erisc, fields] of Object.entries(fieldsByErisc ?? {})) {
        described[erisc] = {};
        for (const [name, value] of Object.entries(fields ?? {})) {
            described[erisc][name] = describeField(name, value, categories?.[name] ?? null);
        }
    }
    return described;
}

// One field: { name, category, kind, value, region }. kind is flag, number or name for a value the builder fed the
// kernel, and l1 or stream_reg for a region capture read, whose `region` holds its address, decode's `decoded`, and
// decode's `analysis` where decode concludes something about the value.
function describeField(name, value, category) {
    if (value === null || value === undefined) return null;
    const field = { name, category, kind: "other", value: null, region: null };
    if (typeof value === "boolean") return { ...field, kind: "flag", value };
    if (typeof value === "number") return { ...field, kind: "number", value };
    if (typeof value === "string") return { ...field, kind: "name", value };
    if ("stream_id" in value || "read_mask" in value) return { ...field, kind: "stream_reg", region: value };
    if ("address" in value && "num_elements" in value) return { ...field, kind: "l1", region: value };
    return { ...field, value };
}

// ---------- Placing, ordering and linking ----------

// Puts each chip in its mesh's grid by mesh_coord, row by row.
function placeChips(mesh, problems) {
    mesh.chipGrid = Array.from({ length: mesh.rows }, () => new Array(mesh.columns).fill(null));
    for (const chip of mesh.chips) {
        if (chip.row < 0 || chip.row >= mesh.rows || chip.column < 0 || chip.column >= mesh.columns) {
            problems.push(`${chip.path} has mesh_coord [${chip.row}, ${chip.column}], outside its ${mesh.rows}×${mesh.columns} mesh.`);
        } else if (mesh.chipGrid[chip.row][chip.column]) {
            problems.push(`${chip.path} and ${mesh.chipGrid[chip.row][chip.column].path} share mesh_coord [${chip.row}, ${chip.column}].`);
        } else {
            mesh.chipGrid[chip.row][chip.column] = chip;
        }
    }
    mesh.chips.sort((first, second) => first.row - second.row || first.column - second.column);
}

function groupRoutersByDirection(chip) {
    chip.routers.sort((first, second) =>
        directionRank(first.direction) - directionRank(second.direction) ||
        (first.plane ?? 0) - (second.plane ?? 0) ||
        first.name.localeCompare(second.name));
    for (const router of chip.routers) {
        const direction = router.direction ?? "?";
        if (!chip.routersByDirection.has(direction)) chip.routersByDirection.set(direction, []);
        chip.routersByDirection.get(direction).push(router);
    }
}

function directionRank(direction) {
    const index = DIRECTION_ORDER.indexOf(direction);
    return index === -1 ? DIRECTION_ORDER.length : index;
}

// Keys such as vc2 and ch10, by the number at their end, so ch10 comes after ch2; then by name.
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
function buildLinks(routersByPath) {
    const links = [];
    const linkByRouterPath = new Map();
    for (const router of routersByPath.values()) {
        const peerPath = router.link?.peerPath;
        if (!peerPath || linkByRouterPath.has(router.path)) continue;
        const peer = routersByPath.get(peerPath) ?? null;
        let check = "both_ends";
        if (!peer) check = "peer_not_loaded";
        else if (peer.link?.peerPath !== router.path) check = "ends_disagree";
        const link = {
            ends: [router, peer],
            endPaths: [router.path, peerPath],
            wrap: router.link.wrap,
            crossRank: router.link.crossRank,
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
function findDiscoverySkippedRouters(ranks, chipsByPath) {
    const routersByCore = new Map();
    for (const chip of chipsByPath.values()) {
        for (const router of chip.routers) {
            if (router.virtualCore) routersByCore.set(`${chip.asicId}/${router.virtualCore.x},${router.virtualCore.y}`, router);
        }
    }
    return ranks.flatMap((rank) => (rank.decoded.capture?.discovery_skipped_cores ?? []).map((skipped) => ({
        asicId: skipped.asic_id,
        core: skipped.core,
        reason: skipped.reason,
        rankNumber: rank.number,
        router: routersByCore.get(`${skipped.asic_id}/${skipped.core.x},${skipped.core.y}`) ?? null,
    })));
}

// Every rank's coverage, added up.
function sumCoverage(ranks) {
    const total = { routers: 0, routersComplete: 0, routersPartial: 0, routersNotRead: 0, regions: 0, regionsUnread: 0 };
    for (const rank of ranks) {
        const coverage = rank.decoded.coverage ?? {};
        total.routers += coverage.num_routers ?? 0;
        total.routersComplete += coverage.num_routers_complete ?? 0;
        total.routersPartial += coverage.num_routers_partial ?? 0;
        total.routersNotRead += coverage.num_routers_not_read ?? 0;
        total.regions += coverage.num_regions ?? 0;
        total.regionsUnread += coverage.num_regions_unread ?? 0;
    }
    return total;
}
