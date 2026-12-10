// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// The router view: one router's facts and activity, then its channels VC by VC. Each sender and receiver card shows
// its ring buffer's slots and what capture read about them: free slots or packets held, packets not credited back
// yet, the credit counters the channel's credits come through, and the connection. On a router built with the channel
// progress log (TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG), decode says which slots hold a packet (channel.slots),
// and each slot is shaded by its state. Without it the capture gives counts only, so every slot is drawn the same and
// the counts are shown beside them.

import { DIRECTION_NAMES, DIRECTION_WORDS, VERDICT_DESCRIPTIONS, liveDirectionsOnVc } from "./capture_model.js";
import { element, formatCount, formatDuration, formatHex } from "./format.js";
import { renderDecodedRegion, renderFieldTable, renderFieldsByCategory, renderPlainValue } from "./field_view.js";
import { renderHeaderSummary, renderSlotHeader } from "./packet_view.js";
import { renderRoutingTable } from "./routing_table_view.js";

/**
 * @typedef {import("./decoded_types.js").ChannelStatus} ChannelStatus
 * @typedef {import("./decoded_types.js").CoreCoordinates} CoreCoordinates
 * @typedef {import("./decoded_types.js").CreditCounterArray} CreditCounterArray
 * @typedef {import("./decoded_types.js").CreditMode} CreditMode
 * @typedef {import("./decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("./decoded_types.js").SlotState} SlotState
 * @typedef {import("./decoded_types.js").SlotsUnknownReason} SlotsUnknownReason
 *
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").ChannelCreditModel} ChannelCreditModel
 * @typedef {import("./model_types.js").ChannelModel} ChannelModel
 * @typedef {import("./model_types.js").DirectionCode} DirectionCode
 * @typedef {import("./model_types.js").FieldsByErisc} FieldsByErisc
 * @typedef {import("./model_types.js").ReceiverChannelModel} ReceiverChannelModel
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 * @typedef {import("./model_types.js").SenderChannelModel} SenderChannelModel
 * @typedef {import("./model_types.js").ShownPacketPath} ShownPacketPath
 * @typedef {import("./model_types.js").SlotHeaderModel} SlotHeaderModel
 * @typedef {import("./model_types.js").SlotRing} SlotRing
 */

/** @type {Record<Exclude<ChannelStatus, "active">, string>} */
const CHANNEL_STATUS_NOTES = {
    vc_not_serviced: "This router doesn't service the VC, so the channel has no slots.",
    mux: "The router's tensix mux carries this channel, so it has no slots in the router.",
    trimmed: "The channel trimming profile turned this channel off, so it has no slots.",
};

// What each slot state means: [label, the CSS class it's shaded with]. A slot decode counts as both pending and held
// (the ring's overlap) gets both classes, and is striped.
/** @type {Record<SlotState, [string, "free" | "pending" | "held"]>} */
const SLOT_STATES = {
    free: ["free", "free"],
    written_not_sent: ["written, not sent", "pending"],
    sent_awaiting_credit: ["sent, awaiting credit", "held"],
    arrived_not_sent_on: ["arrived, not sent on", "pending"],
    sent_on_awaiting_credit: ["sent on, awaiting credit", "held"],
};

/** @type {Record<SlotsUnknownReason, string>} */
const SLOTS_UNKNOWN_NOTES = {
    status_unread: "capture has no read of the ERISC's edm_status, so the log can't be trusted to be from this run",
    not_started: "the ERISC hasn't reported STARTED, so the log holds nothing from this run yet",
    log_unread: "capture has no read of the channel progress log",
    register_unread: "capture has no read of the channel's count register",
    count_out_of_range: "the channel's count register reads above its slots",
    next_slot_outside_ring: "the log's next slot isn't one of this channel's slots",
};
// What a receiver's count means under each of its VC's credit modes.
/** @type {Record<CreditMode, string>} */
const RECEIVER_CREDIT_MODE_NOTES = {
    completion: "The receiver takes a packet once it has issued the packet's forward or local write.",
    first_level_ack: "The receiver takes a packet when it acks it with first-level ack.",
};

// The peer's credit counter array that pairs with each of this router's: the to_sender arrays count credits the
// router has received for its own sender channels; the receiver arrays count credits it has sent for the peer's.
/** @type {Record<CreditCounterArray, CreditCounterArray>} */
const PAIRED_ARRAYS = {
    to_sender_ack: "receiver_ack",
    to_sender_completion: "receiver_completion",
    receiver_ack: "to_sender_ack",
    receiver_completion: "to_sender_completion",
};

/**
 * @typedef {{ onSelectRouter: (routerPath: string | null) => void, onShowPath: (shown: ShownPacketPath) => void }} RouterViewCallbacks
 */

// Builds the view in `panel`. onSelectRouter(routerPath | null) opens another router (a peer, producer or edge), or
// closes the view with null. onShowPath({ label, routerPath, kind, path }) draws a slot's packet path on the hardware
// view.
/**
 * @param {HTMLElement} panel
 * @param {CaptureModel} model
 * @param {RouterViewCallbacks} callbacks
 * @returns {{ showRouter: (routerPath: string | null) => void }}
 */
export function createRouterView(panel, model, { onSelectRouter, onShowPath }) {
    panel.hidden = true;
    panel.replaceChildren();

    /** @param {string | null} routerPath */
    function showRouter(routerPath) {
        const router = routerPath ? model.routersByPath.get(routerPath) ?? null : null;
        panel.hidden = !router;
        if (!router) {
            panel.replaceChildren();
            return;
        }
        const closeButton = element("button", { type: "button", className: "ghost" }, "Close");
        closeButton.addEventListener("click", () => onSelectRouter(null));
        const swatch = element("span", { className: "swatch" });
        swatch.style.background = `var(--plane-${router.plane % 4})`;
        /** @type {(Node | null)[]} */
        const children = [
            element("div", { className: "panel-head" },
                element("h2", { className: "panel-title" }, swatch, ` Router ${router.path}`), closeButton),
            renderFacts(model, router, onSelectRouter),
            renderEriscs(router),
            renderActivity(router),
            renderPacketLayout(model.fabric),
            ...renderVcs(model, router, { onSelectRouter, onShowPath }),
            renderCreditCounters(model, router),
            element("section", { className: "router-section" },
                element("h3", { className: "section-title" }, "Router fields"),
                element("p", { className: "hint" }, "Every field the manifest records for the router, by ERISC and category. Channel fields are in each channel's card."),
                ...renderFieldsByCategory(router.fields)),
            renderRoutingTable(model, router, onSelectRouter),
        ];
        panel.replaceChildren(...children.filter(/** @returns {child is Node} */ (child) => child !== null));
    }

    return { showRouter };
}

// ---------- Facts and activity ----------

/**
 * @param {string} path
 * @param {(routerPath: string | null) => void} onSelectRouter
 * @param {string} [text]
 * @returns {HTMLButtonElement}
 */
function routerButton(path, onSelectRouter, text = path) {
    const button = element("button", { type: "button", className: "link-button" }, text);
    button.addEventListener("click", () => onSelectRouter(path));
    return button;
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {(routerPath: string | null) => void} onSelectRouter
 * @returns {HTMLDListElement}
 */
function renderFacts(model, router, onSelectRouter) {
    const link = router.link;
    const peerPath = link?.peerPath;
    const linkNotes = [link?.edgeCapability.replaceAll("_", " ")];
    if (link?.wrap) linkNotes.push("wrap");
    if (link?.crossRank) linkNotes.push("crosses MPI ranks");
    if (link?.dispatchLink) linkNotes.push("dispatch link");
    const regions = router.capture
        ? Object.entries(router.capture.regions).map(([name, count]) => `${count} ${name}`).join(", ")
        : "";
    /** @type {[string, Node | string][]} */
    const facts = [
        ["Direction", `${router.direction ? DIRECTION_NAMES[router.direction] : "unknown"}, plane ${router.plane}`],
        ["Ethernet channel", String(router.ethChannel)],
        ["Cores", `logical ${formatCore(router.logicalCore)} · virtual ${formatCore(router.virtualCore)}`],
        ["Peer", peerPath ? (model.routersByPath.has(peerPath) ? routerButton(peerPath, onSelectRouter) : `${peerPath} (not loaded)`) : "none"],
        ["Link", linkNotes.filter(Boolean).join(", ") || "none"],
        ["Capture", `${router.captureStatus.replace("_", " ")}${regions ? ` (${regions} regions)` : ""}`],
    ];
    if (router.progressLogEnabled !== null) {
        facts.push(["Progress log", router.progressLogEnabled
            ? "on: each channel's slots are shaded by state"
            : "off: slots show counts only (TT_METAL_FABRIC_ENABLE_CHANNEL_PROGRESS_LOG)"]);
    }
    if (router.chip.localSync?.masterPath === router.path) facts.push(["Local sync", "master for its chip"]);
    return element("dl", { className: "facts" }, facts.map(([label, value]) => element("div", {}, element("dt", {}, label), element("dd", {}, value))));
}

// One subsection per ERISC the router's kernel runs on, each listing what the decoded file records for it under the
// file's own key names (processor, physical_erisc, opt_level, and any key added later).
/** @param {RouterModel} router @returns {HTMLElement} */
function renderEriscs(router) {
    const eriscs = router.eriscs;
    return element("section", { className: "router-section" },
        element("h3", { className: "section-title" }, "ERISCs"),
        element("p", { className: "hint" }, `The ERISCs the router's kernel runs on, in RISC order (num_active_eriscs: ${router.numActiveEriscs}).`),
        eriscs.length ? element("div", { className: "erisc-cards" }, eriscs.map(({ name, facts }) => element("div", { className: "card erisc-card" },
            element("div", { className: "card-head" }, element("b", {}, name)),
            element("dl", { className: "card-facts" }, Object.entries(facts).map(([key, value]) =>
                element("div", {}, element("dt", {}, key), element("dd", {}, renderPlainValue(value)))))))) :
            element("p", { className: "hint" }, "None recorded."));
}

// The verdict, and every heartbeat read it came from: one row per heartbeat, one column per round.
/** @param {RouterModel} router @returns {HTMLElement} */
function renderActivity(router) {
    const activity = router.activity;
    const verdict = router.verdict;
    /** @type {{ label: string, reads: { round: number | null, text: string }[], moved: boolean | null, written: boolean }[]} */
    const heartbeats = [];
    if (activity) {
        heartbeats.push({
            label: "Loop heartbeat",
            reads: activity.loop_heartbeat.reads.map((read) => ({
                round: read.round,
                text: read.count !== null ? String(read.count) : "not the router's",
            })),
            moved: activity.loop_heartbeat.moved,
            written: true,
        });
        for (const heartbeat of activity.telemetry_heartbeats) {
            heartbeats.push({
                label: `erisc${heartbeat.erisc} ${heartbeat.side} telemetry`,
                reads: heartbeat.reads.map((read) => ({ round: read.round, text: String(read.value) })),
                moved: heartbeat.moved,
                written: heartbeat.written,
            });
        }
    }
    const rounds = [...new Set(heartbeats.flatMap((heartbeat) => heartbeat.reads.map((read) => read.round)))]
        .sort((first, second) => Number(first === null) - Number(second === null) || (first ?? 0) - (second ?? 0));
    const stopped = new Set((activity?.stopped ?? []).map((side) => `erisc${side.erisc} ${side.side} telemetry`));
    const table = element("table", { className: "data-table" },
        element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "Heartbeat"),
            rounds.map((round) => element("th", { scope: "col" }, round === null ? "Final read" : `Round ${round}`)),
            element("th", { scope: "col" }, "Moved"))),
        element("tbody", {}, heartbeats.map((heartbeat) => element("tr", { className: stopped.has(heartbeat.label) ? "stopped" : "" },
            element("th", { scope: "row" }, heartbeat.label),
            heartbeat.written ? rounds.map((round) => {
                const read = heartbeat.reads.find((candidate) => candidate.round === round);
                return element("td", {}, read ? read.text : "—");
            }) : element("td", { colSpan: rounds.length || 1, className: "faint" }, "never written"),
            element(
                "td",
                { className: !heartbeat.written || heartbeat.moved === null ? "faint" : "" },
                formatHeartbeatMoved(heartbeat.written, heartbeat.moved),
            )))));
    const stoppedText = (activity?.stopped ?? []).map((side) => `erisc${side.erisc} ${side.side}`).join(", ");
    return element("section", { className: "router-section" },
        element("h3", { className: "section-title" }, "Activity"),
        element("p", { className: "verdict-line" }, element("span", { className: `verdict-dot verdict-${verdict}` }),
            element("b", {}, verdict.replace("_", " ")), `: ${VERDICT_DESCRIPTIONS[verdict]}`,
            stoppedText ? `. Stopped: ${stoppedText}.` : ""),
        heartbeats.length ? element("div", { className: "table-wrap" }, table) : element("p", { className: "hint" }, "No heartbeat reads."));
}

/**
 * Formats a heartbeat row's Moved cell: "—" when never written, "unknown" when too few samples exist, else "yes"/"no".
 * @param {boolean} written
 * @param {boolean | null} moved
 * @returns {string}
 */
export function formatHeartbeatMoved(written, moved) {
    if (!written) return "—";
    if (moved === null) return "unknown";
    return moved ? "yes" : "no";
}

// A slot is a packet header then its payload: the bar is drawn to scale.
/** @param {CaptureModel["fabric"]} fabric @returns {HTMLElement | null} */
function renderPacketLayout(fabric) {
    const { headerBytes, slotBytes, maxPayloadBytes: payloadBytes } = fabric;
    if (!headerBytes || !slotBytes) return null;
    const headerShare = Math.max((headerBytes / slotBytes) * 100, 4);
    return element("section", { className: "router-section" },
        element("h3", { className: "section-title" }, "Packet slot"),
        element("div", { className: "slot-anatomy" },
            element("div", { className: "anatomy-bar" },
                element("span", { className: "anatomy-header", style: { flexBasis: `${headerShare}%` } }),
                element("span", { className: "anatomy-payload" })),
            element("p", { className: "anatomy-labels" },
                element("span", { className: "anatomy-key header" }), element("b", {}, `${headerBytes} B`), ` header (${fabric.packetHeader})`,
                element("span", { className: "anatomy-key payload" }), element("b", {}, `${(payloadBytes || slotBytes - headerBytes).toLocaleString("en-US")} B`),
                " payload at most · ", element("b", {}, `${slotBytes.toLocaleString("en-US")} B`), " per slot")));
}

// ---------- Channels ----------

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {RouterViewCallbacks} callbacks
 * @returns {HTMLElement[]}
 */
function renderVcs(model, router, callbacks) {
    return router.vcs.map((vc) => {
        const senders = router.senders.filter((channel) => channel.vc === vc);
        const receivers = router.receivers.filter((channel) => channel.vc === vc);
        const peerPath = router.link?.peerPath ?? "the peer";
        return element("section", { className: "router-section vc-block" },
            element("div", { className: "vc-head" }, element("h3", {}, vc.toUpperCase()),
                element("span", {}, `${formatCount(senders.length, "sender")}, ${formatCount(receivers.length, "receiver")}`)),
            router.vcFields[vc] ? renderChannelFields(router.vcFields[vc], "VC fields") : null,
            element("div", { className: "vc-columns" },
                element("div", { className: "vc-column" }, element("p", { className: "column-title" }, `Senders · out to ${peerPath}`),
                    senders.length ? senders.map((channel) => renderSender(model, router, channel, callbacks))
                        : element("p", { className: "hint" }, "None on this VC.")),
                element("div", { className: "vc-column" }, element("p", { className: "column-title" }, `Receivers · in from ${peerPath}`),
                    receivers.length ? receivers.map((channel) => renderReceiver(model, router, channel, callbacks))
                        : element("p", { className: "hint" }, "None on this VC."))));
    });
}

/** @param {CoreCoordinates} core @returns {string} */
function formatCore(core) {
    return `${core.x}, ${core.y}`;
}

/**
 * @param {string} kind
 * @param {string} name
 * @param {ChannelModel} channel
 * @param {[string, Node | string, string | null | undefined][]} rows
 * @param {(Node | null | undefined)[]} extra
 * @returns {HTMLDivElement}
 */
function channelCard(kind, name, channel, rows, extra) {
    const status = channel.status;
    const head = element("div", { className: "card-head" }, element("b", {}, `${kind} ${name}`),
        element("span", { className: `pill status-${status}` }, status.replaceAll("_", " ")));
    if (status !== "active") {
        return element("div", { className: "card off" }, head,
            element("p", { className: "hint" }, CHANNEL_STATUS_NOTES[status]), ...extra);
    }
    return element("div", { className: "card" }, head,
        element("dl", { className: "card-facts" }, rows.map(([label, value, note]) => element("div", {},
            element("dt", {}, label), element("dd", {}, value, note ? element("span", { className: "note-line" }, note) : null)))),
        ...extra);
}

// A bar filled to count of depth. Every bar shows slots in use (not sent, held, or not credited back), never which.
/**
 * @param {number} count
 * @param {number} depth
 * @param {string} tone
 * @returns {HTMLSpanElement}
 */
function meter(count, depth, tone) {
    const share = depth ? Math.min(Math.max(count / depth, 0), 1) * 100 : 0;
    return element("span", { className: `meter ${tone}`, role: "img", ariaLabel: `${count} of ${depth}` }, element("span", { style: { width: `${share}%` } }));
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {SenderChannelModel} channel
 * @param {RouterViewCallbacks} callbacks
 * @returns {HTMLDivElement}
 */
function renderSender(model, router, channel, callbacks) {
    const { onSelectRouter } = callbacks;
    const { freeSlots, connection, connectionInfo, producerCursor: cursor, producer } = channel;
    const uncredited = channel.uncreditedAtPeer;
    const producerName = producer?.routerPath?.split("/").at(-1) ?? null;

    /** @type {Node | string} */
    let fedBy = "unknown";
    if (producer?.kind === "worker") {
        const xy = connectionInfo?.worker_xy;
        fedBy = `a worker${xy ? ` at NoC (${xy.x}, ${xy.y})` : ""}`;
    } else if (producer?.kind === "tensix_mux") {
        fedBy = "the tensix mux";
    } else if (producer?.routerPath) {
        fedBy = element(
            "span",
            {},
            "sibling ",
            model.routersByPath.has(producer.routerPath)
                ? routerButton(producer.routerPath, onSelectRouter, producerName ?? producer.routerPath)
                : producer.routerPath,
        );
    }

    /** @type {[string, Node | string, string | null | undefined][]} */
    const rows = [
        ["Fed by", fedBy, channel.isInjection ? "an injection channel" : null],
        ["Serviced by", channel.servicedBy.join(", ") || "none", null],
    ];
    if (freeSlots && freeSlots.depth !== null) {
        const detailUnsent = typeof freeSlots.detail !== "string" && freeSlots.detail.kind === "sender_free_slots_detail"
            ? freeSlots.detail.unsent
            : null;
        const unsent = detailUnsent ?? freeSlots.depth - freeSlots.count;
        rows.push(["Not sent yet", element("span", { className: "meter-line" }, meter(unsent, freeSlots.depth, unsent ? "busy" : "idle"),
            `${unsent} of ${freeSlots.depth} slots`), `free_slots reads ${freeSlots.count}: slots not holding a packet waiting to be sent`]);
    } else if (freeSlots) {
        rows.push(["Free slots", String(freeSlots.count), null]);
    }
    if (uncredited) {
        rows.push(["Uncredited at peer", element("span", { className: "meter-line" },
            meter(uncredited.value, freeSlots?.depth ?? 0, uncredited.value ? "waiting" : "idle"), `${uncredited.value} packets`),
        `sent over Ethernet, credits not back to ${producerName ?? "the producer"} yet: its edge's ${uncredited.producer_uncredited} uncredited less ${uncredited.unsent} not sent here, read ${formatDuration(uncredited.read_apart_ns / 1e6)} apart`]);
    } else if (producer?.kind === "worker") {
        rows.push(["Uncredited at peer", element("span", { className: "faint" }, "not known"), "a worker has no edge count to compare against"]);
    }
    for (const credit of channel.credits) {
        const { label, value, note } = describeCredit(model, router, credit);
        rows.push([label, value, note]);
    }
    const slots = channel.slots;
    if (slots?.record) {
        const { record } = slots;
        const firstLevelAck = slots.credit_mode === "first_level_ack";
        /** @type {readonly ["first_level_acked" | "completed", "first_level_acked" | "completed"]} */
        const [creditName, otherName] = firstLevelAck ? ["first_level_acked", "completed"] : ["completed", "first_level_acked"];
        rows.push(["Logged progress", keyValueList([
            ["sent", record.sent],
            [creditName, element("b", {}, String(record[creditName]))],
            [otherName, record[otherName]],
            ["next_slot_addr", formatHex(record.next_slot_addr)],
        ]), `the channel progress log: packets sent over Ethernet, and the credits that free them, which come at ${firstLevelAck ? "first-level ack" : "completion"} here. sent less the bold count is the slots sent and still held.`]);
    }
    if (connection || connectionInfo) {
        const connectedName = producer?.kind === "worker" ? "worker" : producerName ?? "producer";
        rows.push(["Producer connection", keyValueList([
            ["connection", connection ? renderPlainValue(connection) : null],
            ["worker_xy", connectionInfo ? renderPlainValue(connectionInfo.worker_xy) : null],
            ["edm_read_counter", connectionInfo?.edm_read_counter],
        ]), `the ${connectedName}'s connection to this channel: connection is the state the producer and router write, conn_info where the producer is and the router's read counter`]);
    }
    if (cursor) {
        rows.push([
            "Producer cursor",
            keyValueList(Object.entries(cursor).filter(([key]) => key !== "kind")),
            "buffer_index_sem: where the worker keeps its write cursor across connections. It doesn't say which slots hold packets.",
        ]);
    }
    return channelCard("Sender", channel.name, channel, rows,
        [renderSlotStrip(model, router, channel, callbacks), renderChannelFields(channel.fields)]);
}

// Keys and values on their own lines, under the decoded file's key names. Null values are left out.
/**
 * @param {[string | null, Node | string | number | boolean | null | undefined][]} entries
 * @returns {HTMLDListElement}
 */
function keyValueList(entries) {
    return element("dl", { className: "key-values" }, entries
        .filter(/** @returns {entry is [string, Node | string | number | boolean]} */ (entry) => entry[0] !== null && entry[1] !== null && entry[1] !== undefined)
        .map(([key, value]) => element("div", {}, element("dt", {}, key), element("dd", {}, value instanceof Node ? value : String(value)))));
}

// A sender channel's credit counter. `completed` is a running total since startup of the channel's packets the peer's
// receiver has finished with (their forwards or writes done); `acked`, of those it has acked with first-level ack.
/** @type {Record<ChannelCreditModel["name"], [string, string]>} */
const CREDIT_LABELS = {
    completed: ["Completions from peer", "packets from this channel the peer's receiver has finished with, in total since startup"],
    acked: ["Acks from peer", "packets from this channel the peer's receiver has acked with first-level ack, in total since startup"],
};

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {ChannelCreditModel} credit
 * @returns {{ label: string, value: HTMLDListElement, note: string }}
 */
function describeCredit(model, router, credit) {
    const { array: arrayName, index } = credit;
    const own = readCounter(router, arrayName, index);
    const peer = findPeer(model, router);
    const pairedName = PAIRED_ARRAYS[arrayName];
    const paired = peer ? readCounter(peer, pairedName, index) : null;
    const [label, meaning] = CREDIT_LABELS[credit.name];
    return {
        label,
        value: keyValueList([
            [`${arrayName}[${index}]`, element("b", {}, String(own ?? "?"))],
            peer ? [`${peer.name}'s ${pairedName}[${index}]`, element("b", {}, String(paired ?? "?"))] : [null, null],
        ]),
        note: `${meaning}. The first is this router's copy, the second the peer's own count.`,
    };
}

/**
 * @param {RouterModel} router
 * @param {CreditCounterArray} arrayName
 * @param {number} index
 * @returns {number | null}
 */
function readCounter(router, arrayName, index) {
    const value = router.creditCounters.find((counter) => counter.name === arrayName)?.elements[index];
    return value === undefined ? null : value;
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @returns {RouterModel | null}
 */
function findPeer(model, router) {
    return router.link ? model.routersByPath.get(router.link.peerPath) ?? null : null;
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {ReceiverChannelModel} channel
 * @param {RouterViewCallbacks} callbacks
 * @returns {HTMLDivElement}
 */
function renderReceiver(model, router, channel, callbacks) {
    const { onSelectRouter } = callbacks;
    const { packetsSent, completionGroupSize: groupSize, vc } = channel;
    /** @type {[string, Node | string, string | null | undefined][]} */
    const rows = [
        ["Serviced by", channel.servicedBy.join(", ") || "none", null],
        ["Forwards on", channel.forwardsOnVcs.join(", ") || "none", null],
    ];
    if (packetsSent && packetsSent.depth !== null) {
        const creditMode = typeof packetsSent.detail !== "string" && packetsSent.detail.kind === "receiver_pkts_sent_detail"
            ? packetsSent.detail.credit_mode
            : null;
        rows.push(["Held", element("span", { className: "meter-line" },
            meter(packetsSent.count, packetsSent.depth, packetsSent.count >= packetsSent.depth ? "full" : packetsSent.count ? "busy" : "idle"),
            `${packetsSent.count} of ${packetsSent.depth} slots`),
        `pkts_sent: packets the peer sent that the receiver hasn't taken yet. ${creditMode ? RECEIVER_CREDIT_MODE_NOTES[creditMode] : ""}`]);
    } else if (packetsSent) {
        rows.push(["Packets sent", String(packetsSent.count), null]);
    }
    const slots = channel.slots;
    if (slots?.record) {
        const { record } = slots;
        rows.push(["Logged progress", keyValueList([
            ["next_index", record.next_index],
            ["uncredited", element("b", {}, String(record.uncredited))],
            ["packets_ready", record.packets_ready],
        ]), `the channel progress log: the oldest packet not sent on yet, the slots sent on but not credited back to the peer, and${slots.credit_mode === "first_level_ack" ? " the slots acked but not sent on" : " the router's copy of pkts_sent"}.`]);
    }
    if (groupSize !== null) rows.push(["Completion group", `${groupSize} slot${groupSize === 1 ? "" : "s"}`, "credits go back to the peer a group at a time"]);
    rows.push(["Credits sent to peer", renderCreditsToPeer(model, router, vc),
        "per sender channel of the peer: the running total of its packets this receiver has finished with (completed) or acked, beside the peer's copy of the same total. Hover a line for the counters."]);
    return channelCard("Receiver", channel.name, channel, rows,
        [renderDownstreamEdges(model, router, vc, onSelectRouter),
            renderSlotStrip(model, router, channel, callbacks), renderChannelFields(channel.fields)]);
}

// The credits this router has sent back for each of the peer's sender channels on the VC, beside what the peer has
// received: this router's receiver arrays and the peer's to_sender arrays, both indexed by the peer's channel.
/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {string} vc
 * @returns {HTMLSpanElement}
 */
function renderCreditsToPeer(model, router, vc) {
    const peer = findPeer(model, router);
    if (!peer) return element("span", { className: "faint" }, "the peer isn't loaded, so its channels aren't known; see the credit counters below");
    const lines = [];
    for (const channel of peer.senders.filter((sender) => sender.vc === vc)) {
        for (const credit of channel.credits) {
            const peerArray = credit.array;
            const ownArray = PAIRED_ARRAYS[peerArray];
            const own = readCounter(router, ownArray, credit.index);
            const theirs = readCounter(peer, peerArray, credit.index);
            lines.push(element("span", { title: `${ownArray}[${credit.index}] here, ${peerArray}[${credit.index}] on ${peer.path}` },
                element("span", { className: "faint" }, `${peer.name} ${channel.name} ${credit.name}: `),
                element("b", {}, String(own ?? "?")), " sent",
                element("span", { className: "faint" }, ` · ${peer.name} received `), element("b", {}, String(theirs ?? "?"))));
        }
    }
    return lines.length ? element("span", { className: "stacked" }, lines) : element("span", { className: "faint" }, "none");
}

// Each sibling sender channel the receiver forwards into, with the free slots the router sees there.
/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {string} vc
 * @param {(routerPath: string | null) => void} onSelectRouter
 * @returns {HTMLDivElement | null}
 */
function renderDownstreamEdges(model, router, vc, onSelectRouter) {
    const edges = router.edges.filter((edge) => edge.vc === vc);
    if (!edges.length) return null;
    // In 1D there are no live directions: a packet's route only says whether to forward, to the one downstream.
    const live = liveDirectionsOnVc(router, vc);
    return element("div", { className: "edges-block" },
        element("p", { className: "column-title" }, "Forwards into"),
        element("ul", { className: "edge-list" }, edges.map((edge) => {
            const downstreamPath = edge.downstream.routerPath;
            const downstream = downstreamPath ? model.routersByPath.get(downstreamPath) ?? null : null;
            const { freeSlots } = edge;
            const isLive = live === null || (downstream?.direction ? live.includes(DIRECTION_WORDS[downstream.direction]) : false);
            const target = element("span", {},
                downstream && downstreamPath ? routerButton(downstreamPath, onSelectRouter, downstream.name) : downstreamPath ?? "unknown",
                ` ${edge.downstream.vc ?? ""} ${edge.downstream.name ?? ""}`);
            const uncredited = freeSlots && typeof freeSlots.detail !== "string" && freeSlots.detail.kind === "downstream_free_slots_detail"
                ? freeSlots.detail.uncredited
                : null;
            const counts = freeSlots && freeSlots.depth !== null
                ? element("span", { className: "meter-line" }, meter(freeSlots.depth - freeSlots.count, freeSlots.depth, freeSlots.count === 0 ? "full" : freeSlots.count < freeSlots.depth ? "busy" : "idle"),
                    `${freeSlots.count} of ${freeSlots.depth} free`, uncredited ? element("span", { className: "faint" }, ` · ${uncredited} uncredited`) : null)
                : element("span", { className: "faint" }, freeSlots ? `free_slots ${freeSlots.count}` : "no free slots read");
            return element("li", { className: isLive ? "live" : "idle" },
                element("span", { className: "edge-name" }, edge.name), target, counts,
                element("span", { className: "faint" }, isLive ? (live === null ? "forwards here (1D)" : "a live direction") : "connected, not a live direction"),
                edge.throughTensixMux ? element("span", { className: "faint" }, "through the tensix mux") : null);
        })));
}

// One box per slot. With the channel progress log, the slots are laid out as a ring (renderSlotRing): shaded by the
// states decode gives them (channel.slots.state when it's a slot_ring), striped when a slot has two, with the pointers
// and each run's state and count under them. Without it, capture has counts, not which slots hold a packet, so the
// slots are drawn in order, alike, and a slot never written (its header all zeros) is hollow. Hovering a slot shows
// its address, its state and the header last written to it, which may be from a packet long gone; clicking it opens
// that header and its path below the slots.
/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {ChannelModel} slotChannel
 * @param {RouterViewCallbacks} callbacks
 * @returns {HTMLDivElement | null}
 */
function renderSlotStrip(model, router, slotChannel, { onSelectRouter, onShowPath }) {
    const { ringBuffer } = slotChannel;
    if (!ringBuffer) return null;
    const slotCount = ringBuffer.def.num_elements;
    const slotBytes = ringBuffer.def.element_size;
    const caption = `${slotCount} slots × ${slotBytes.toLocaleString("en-US")} B = ${(slotCount * slotBytes).toLocaleString("en-US")} B at ${formatHex(ringBuffer.def.address)}`;
    const { slotHeaders } = slotChannel;
    const slotState = slotChannel.slots?.state ?? null;
    const ring = slotState !== null && typeof slotState !== "string" ? slotState : null;
    const unknownReason = typeof slotState === "string" ? slotState : null;
    if (slotHeaders === null && !ring) {
        return element("div", { className: "slot-block" },
            element("p", { className: "column-title" }, "Slots"),
            renderSlotsUnknown(unknownReason),
            element("p", { className: "slots-caption" }, caption),
            element("p", { className: "hint" }, "Slot headers not decoded: ", renderDecodedRegion(ringBuffer.decoded), "."));
    }
    const decodedSlotHeaders = slotHeaders;
    const neverWritten = decodedSlotHeaders ? decodedSlotHeaders.filter((slotHeader) => slotHeader === null).length : 0;
    const unreadCount = decodedSlotHeaders ? Math.max(0, slotCount - decodedSlotHeaders.length) : 0;
    const readout = element("p", { className: "slot-readout" }, "Hover a slot for its address and last header; click it to open the header.");
    const detail = element("div", { className: "slot-detail-holder" });
    const strip = element("div", { className: "slots", role: "group", ariaLabel: "Slots" });
    strip.style.setProperty("--slot-count", String(slotCount));
    /** @type {HTMLButtonElement[]} */
    const slotButtons = [];
    /** @type {number | null} */
    let openIndex = null;
    /** @param {number} index */
    const addressOf = (index) => ringBuffer.def.address + index * slotBytes;
    const channelLabel = `${router.path} ${slotChannel.kind} ${slotChannel.vc} ${slotChannel.name}`;
    /** @param {number} index @returns {SlotState[]} */
    const statesOf = (index) => ring?.states[index] ?? [];

    // Opens slot `index`, or closes it when it's already open.
    /** @param {number} index */
    function openSlot(index) {
        openIndex = openIndex === index ? null : index;
        slotButtons.forEach((button, buttonIndex) => button.setAttribute("aria-pressed", String(buttonIndex === openIndex)));
        if (openIndex === null) {
            detail.replaceChildren();
            return;
        }
        if (decodedSlotHeaders === null || index >= decodedSlotHeaders.length) {
            detail.replaceChildren(element("div", { className: "slot-detail" },
                element("p", { className: "hint" }, "Not read: this slot's header wasn't decoded.")));
            return;
        }
        const slotHeader = decodedSlotHeaders[index];
        detail.replaceChildren(renderSlotHeader(model, { router, kind: slotChannel.kind, index, address: addressOf(index), slotHeader }, {
            onSelectRouter,
            onShowPath: () => onShowPath({ label: `${channelLabel} slot ${index}`, routerPath: router.path, kind: slotChannel.kind, path: slotHeader?.path ?? [] }),
        }));
    }

    for (let index = 0; index < slotCount; index++) {
        const hasSlot = decodedSlotHeaders !== null && index < decodedSlotHeaders.length;
        const slotHeader = hasSlot ? decodedSlotHeaders[index] : undefined;
        const states = statesOf(index);
        const classes = ["slot", ...slotStateClasses(states)];
        if (!ring) {
            if (!hasSlot) classes.push("unread");
            else if (!slotHeader) classes.push("never-written");
        }
        const slot = element("button", { type: "button", className: classes.join(" "), ariaLabel: `Slot ${index}` });
        slot.setAttribute("aria-pressed", "false");
        const describe = () => {
            const stateText = ring ? ` · ${describeSlotStates(states)}` : "";
            readout.textContent = `Slot ${index} of ${slotCount} · ${formatHex(addressOf(index))}${stateText} · ${describeSlotHeader(slotHeader)}`;
        };
        slot.addEventListener("pointerenter", describe);
        slot.addEventListener("focus", describe);
        slot.addEventListener("click", () => openSlot(index));
        slotButtons.push(slot);
    }
    if (!ring) strip.append(...slotButtons);
    return element("div", { className: "slot-block" },
        element("p", { className: "column-title" }, "Slots"),
        renderSlotsUnknown(unknownReason),
        ring ? renderSlotRing(slotChannel.kind, ring, slotButtons) : strip,
        element("p", { className: "slots-caption" },
            caption,
            decodedSlotHeaders === null
                ? [" · slot headers not decoded: ", renderDecodedRegion(ringBuffer.decoded)]
                : [
                    !ring && neverWritten ? ` · ${neverWritten} never written (hollow)` : "",
                    unreadCount ? ` · ${unreadCount} not read` : "",
                ]),
        readout,
        detail,
        decodedSlotHeaders ? renderHeaderSummary(model, decodedSlotHeaders, onSelectRouter) : null);
}

// The CSS classes a slot is shaded with: state-pending, state-held, state-overlap (both, striped), or state-free.
/** @param {SlotState[]} states @returns {string[]} */
function slotStateClasses(states) {
    const kinds = new Set(states.map((state) => SLOT_STATES[state][1]));
    if (kinds.has("pending") && kinds.has("held")) return ["state-overlap"];
    return [...kinds].map((kind) => `state-${kind}`);
}

/** @param {SlotState[]} states @returns {string} */
function describeSlotStates(states) {
    if (!states.length) return "state not known";
    const text = states.map((state) => SLOT_STATES[state][0]).join(" and ");
    return states.length > 1 ? `${text}: counted as both` : text;
}

// Why decode couldn't tell the slots' states, on a router with the log on. Nothing otherwise.
/** @param {SlotsUnknownReason | null} reason @returns {HTMLParagraphElement | null} */
function renderSlotsUnknown(reason) {
    if (!reason) return null;
    return element("p", { className: "slots-caption slot-states-unknown" },
        `Slot states not known: ${SLOTS_UNKNOWN_NOTES[reason]}`);
}

// The pointers drawn under a ring, by channel kind: each one's name, where it is, and what it means. Held slots end
// just before next_slot, pending ones start at it.
/**
 * @param {"sender" | "receiver"} kind
 * @param {SlotRing} ring
 * @returns {{ name: string, slot: number, note: string }[]}
 */
function findSlotPointers(kind, ring) {
    const depth = ring.states.length;
    /** @param {number} offset @returns {number} */
    const at = (offset) => ((ring.next_slot + offset) % depth + depth) % depth;
    if (kind === "sender") {
        return [
            { name: "credit", slot: at(-ring.held), note: "the oldest slot still held: freed when the peer credits it" },
            { name: "send", slot: ring.next_slot, note: "the next slot the router sends over Ethernet" },
            { name: "write", slot: at(ring.pending), note: "where the producer writes its next packet" },
        ];
    }
    return [
        { name: "credit", slot: at(-ring.held), note: "the oldest slot not credited back to the peer yet" },
        { name: "head", slot: ring.next_slot, note: "the oldest packet not sent on: the one the receiver works on next" },
        { name: "arrive", slot: at(ring.pending), note: "where the peer's next packet lands" },
    ];
}

// The slots in ring order from the oldest held slot: slot numbers above, each slot shaded by its states, the pointers
// under the slot each points at, and under each run of slots in the same states, what they are and how many.
// `slotButtons` holds each slot's button, by slot index.
/**
 * @param {"sender" | "receiver"} kind
 * @param {SlotRing} ring
 * @param {HTMLButtonElement[]} slotButtons
 * @returns {HTMLDivElement}
 */
function renderSlotRing(kind, ring, slotButtons) {
    const depth = ring.states.length;
    const start = ((ring.next_slot - ring.held) % depth + depth) % depth;
    const order = Array.from({ length: depth }, (_, position) => (start + position) % depth);
    const grid = element("div", { className: "slot-ring", role: "group", ariaLabel: "Slots, oldest held first" });
    grid.style.setProperty("--slot-count", String(depth));
    /**
     * @template {HTMLElement} T
     * @param {T} node
     * @param {number} column
     * @param {number} row
     * @param {number} [span]
     * @returns {T}
     */
    const place = (node, column, row, span = 1) => {
        node.style.gridColumn = `${column} / span ${span}`;
        node.style.gridRow = String(row);
        return node;
    };
    /** @type {Map<number, { name: string, slot: number, note: string }[]>} */
    const pointersBySlot = new Map();
    for (const pointer of findSlotPointers(kind, ring)) {
        pointersBySlot.set(pointer.slot, [...(pointersBySlot.get(pointer.slot) ?? []), pointer]);
    }
    order.forEach((slot, position) => {
        const column = position + 1;
        grid.append(place(element("span", { className: "slot-number" }, `slot ${slot}`), column, 1));
        grid.append(place(slotButtons[slot], column, 2));
        const pointers = pointersBySlot.get(slot) ?? [];
        if (pointers.length) {
            grid.append(place(element("span", { className: "slot-pointers" }, pointers.map((pointer) =>
                element("span", { className: "slot-pointer", title: pointer.note }, "▲ ", pointer.name))), column, 3));
        }
    });
    // Runs of slots in the same states, in ring order.
    /** @param {number} position @returns {string} */
    const stateKey = (position) => ring.states[order[position]].join("+");
    let runStart = 0;
    for (let position = 1; position <= depth; position++) {
        if (position < depth && stateKey(position) === stateKey(runStart)) continue;
        const states = ring.states[order[runStart]];
        const count = position - runStart;
        const label = describeSlotStates(states);
        grid.append(place(element("span", { className: `slot-run ${slotStateClasses(states).join(" ")}` },
            element("span", {}, label.charAt(0).toUpperCase() + label.slice(1)),
            element("span", { className: "faint" }, formatCount(count, "slot"))), runStart + 1, 4, count));
        runStart = position;
    }
    return element("div", { className: "slot-ring-holder" }, grid,
        ring.overlap ? element("p", { className: "slots-caption slot-states-unknown" },
            `${formatCount(ring.overlap, "slot")} counted as both: the log and the count register disagree`) : null);
}

/** @param {SlotHeaderModel | null | undefined} slotHeader @returns {string} */
function describeSlotHeader(slotHeader) {
    if (slotHeader === undefined) return "not read";
    if (slotHeader === null) return "never written";
    const { header, path } = slotHeader;
    const destination = header.route.kind === "route2d" ? header.route.dst : path?.at(-1)?.chip ?? null;
    return `last header: ${header.noc_send_type}, ${header.payload_size_bytes.toLocaleString("en-US")} B payload${destination ? `, to ${destination}` : ""}`;
}

/** @param {FieldsByErisc} fieldsByErisc @param {string} [label] @returns {HTMLDetailsElement | null} */
function renderChannelFields(fieldsByErisc, label = "All fields") {
    const count = new Set(Object.values(fieldsByErisc).flatMap((fields) => Object.keys(fields))).size;
    if (!count) return null;
    return element("details", { className: "field-group" }, element("summary", {}, label, element("span", { className: "faint" }, ` · ${count}`)),
        renderFieldTable(fieldsByErisc));
}

// ---------- Credit counters ----------

// The router's four credit counter arrays, one row each. A cell a channel's credits point at is named on hover; the
// to_sender arrays are indexed by this router's sender channels, the receiver arrays by the peer's.
/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @returns {HTMLElement | null}
 */
function renderCreditCounters(model, router) {
    const arrays = router.creditCounters;
    if (!arrays.length) return null;
    const peer = findPeer(model, router);
    const ownNames = channelNamesByCounter(router);
    const peerNames = peer ? channelNamesByCounter(peer) : new Map();
    const width = Math.max(...arrays.map((counter) => counter.elements.length), 0);
    const table = element("table", { className: "data-table counters-table" },
        element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "Array"),
            Array.from({ length: width }, (_, index) => element("th", { scope: "col" }, String(index))))),
        element("tbody", {}, arrays.map((counter) => {
            const ownIndexed = counter.indexedBy === "own_sender_channel";
            const names = ownIndexed ? ownNames : peerNames;
            const owner = ownIndexed ? router.name : peer?.name ?? "the peer";
            return element("tr", {},
                element("th", { scope: "row", title: `${counter.indexedBy.replaceAll("_", " ")} · at ${formatHex(counter.address)}` }, counter.name,
                    element("span", { className: "faint" }, ` · ${owner}'s channels`)),
                Array.from({ length: width }, (_, index) => {
                    const value = counter.elements[index];
                    const channelName = names.get(index);
                    return element("td", { className: channelName ? "used" : "unused", title: channelName ? `${owner} ${channelName}` : "no channel here" },
                        value === undefined ? "" : String(value));
                }));
        })));
    return element("section", { className: "router-section" },
        element("h3", { className: "section-title" }, "Credit counters"),
        element("p", { className: "hint" }, "Sender channels get their credits back through these L1 counters. Columns are channels by compact index; the bright ones belong to a channel (hover for which)."),
        element("div", { className: "table-wrap" }, table));
}

// Which sender channel each counter index belongs to, from the channels' credits: { index → "vc0 ch1" }.
/** @param {RouterModel} router @returns {Map<number, string>} */
function channelNamesByCounter(router) {
    /** @type {Map<number, string>} */
    const names = new Map();
    for (const channel of router.senders) {
        for (const credit of channel.credits) names.set(credit.index, `${channel.vc} ${channel.name}`);
    }
    return names;
}
