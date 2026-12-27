// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// A ring buffer slot's packet header, as decode wrote it: the header's own members, its NoC command and its route, and,
// from the ring buffer's analysis, the path the route takes, hop by hop, from the receiver that reads the packet next.
// The path is the route as written; beside each hop the view shows what decode leaves to it, the hop router's live
// directions and whether its receiver has forwarding disabled. A slot's header is the last one written to it, whether
// or not its packet is still there.

import { element, formatHex } from "./format.js";
import { renderPlainValue } from "./field_view.js";

/**
 * @typedef {import("./decoded_types.js").ActionBit} ActionBit
 * @typedef {import("./decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("./decoded_types.js").NocAddress} NocAddress
 * @typedef {import("./decoded_types.js").PathEnd} PathEnd
 *
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").NocCommand} NocCommand
 * @typedef {import("./model_types.js").PacketHeaderView} PacketHeaderView
 * @typedef {import("./model_types.js").PacketRoute} PacketRoute
 * @typedef {import("./model_types.js").PathNode} PathNode
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 * @typedef {import("./model_types.js").SlotHeaderModel} SlotHeaderModel
 */

/** @type {Record<PathEnd, string>} */
const PATH_END_NOTES = {
    delivered: "the hop delivers to its chip and sends the packet nowhere else",
    no_action: "the hop's action is empty: nothing to deliver and nowhere to forward",
    off_mesh: "the route leaves the edge of a mesh that doesn't wrap that way",
    unknown_chip: "the route crosses a Z link decode can't follow",
    loops: "the route reaches a chip and side it already reached",
    leaves_mesh: "the route crosses an intermesh link, whose far side rewrites the route",
};

// The direction each of a 2D action byte's bits sends the packet, or null for local delivery.
/** @type {Record<ActionBit, EthChanDirections | null>} */
const ACTION_BIT_DIRECTIONS = {
    action_east: "east",
    action_west: "west",
    action_north: "north",
    action_south: "south",
    action_z: "z",
    action_local_deliver: null,
};

// The router path without its mesh, "C1/E0", for a table that has many.
/** @param {string | null | undefined} path @returns {string} */
function shortRouterPath(path) {
    return path ? path.split("/").slice(1).join("/") : "";
}

// What one slot's header says, and its path. `slot` is { router, kind ("sender" | "receiver"), index, address,
// slotHeader }, slotHeader being the channel's { header, path } entry or null. onShowPath() draws the path on the
// hardware view; onSelectRouter(path) opens a hop's router.
/**
 * @param {CaptureModel} model
 * @param {{ router: RouterModel, kind: "sender" | "receiver", index: number, address: number, slotHeader: SlotHeaderModel | null }} slot
 * @param {{ onSelectRouter: (routerPath: string) => void, onShowPath: () => void }} callbacks
 * @returns {HTMLDivElement}
 */
export function renderSlotHeader(model, slot, { onSelectRouter, onShowPath }) {
    const { router, kind, slotHeader } = slot;
    if (!slotHeader) {
        return element("div", { className: "slot-detail" },
            element("p", { className: "hint" }, "Never written: the slot's header is all zeros, as routers leave it at startup."));
    }
    const { header, path } = slotHeader;
    const showButton = element("button", { type: "button", className: "ghost" }, "Show on hardware");
    showButton.addEventListener("click", onShowPath);
    const firstNode = path?.[0] ?? null;
    const firstLocation = firstNode
        ? (firstNode.kind === "hop" ? firstNode.router ?? firstNode.chip : firstNode.chip)
        : null;
    const startNote = kind === "sender"
        ? `The path starts at the receiver that reads the packet next, ${firstLocation ?? "the peer"}, across ${router.name}'s link.`
        : `The path starts here, at ${router.name}'s receiver.`;
    return element("div", { className: "slot-detail" },
        element("div", { className: "slot-detail-head" },
            element("b", {}, `Slot ${slot.index}`), element("span", { className: "faint" }, ` · ${formatHex(slot.address)}`), showButton),
        element("p", { className: "hint" }, "The header last written to this slot. The capture doesn't say whether its packet is still here."),
        element("div", { className: "header-grid" },
            element("div", {}, element("p", { className: "column-title" }, "Header"), renderHeaderMembers(header)),
            element("div", {}, element("p", { className: "column-title" }, "Command"), renderCommand(header.command)),
            element("div", {}, element("p", { className: "column-title" }, "Route"), renderRoute(header.route))),
        element("p", { className: "column-title" }, `Path · ${describePathShape(path)}`),
        element("p", { className: "hint" }, startNote),
        renderPathList(model, path ?? [], onSelectRouter));
}

/**
 * @param {[string, Node | string | undefined][]} entries
 * @returns {HTMLDListElement}
 */
function keyValues(entries) {
    return element("dl", { className: "key-values" }, entries.filter(([, value]) => value !== undefined)
        .map(([key, value]) => element("div", {}, element("dt", {}, key), element("dd", {}, value))));
}

/**
 * @param {PacketHeaderView} header
 * @returns {HTMLDListElement}
 */
function renderHeaderMembers(header) {
    return keyValues([
        ["noc_send_type", header.noc_send_type],
        ["payload_size_bytes", `${header.payload_size_bytes.toLocaleString("en-US")} B`],
        ["src_ch_id", String(header.src_ch_id)],
    ]);
}

// A NoC address { x, y, address } reads as "(x, y) 0x…"; anything else as the decoded file has it.
/**
 * @param {unknown} value
 * @returns {value is NocAddress}
 */
function isNocAddress(value) {
    return Boolean(
        value && typeof value === "object" && !Array.isArray(value) &&
        "x" in value && "y" in value && "address" in value && Object.keys(value).length === 3,
    );
}

/**
 * @param {unknown} value
 * @param {string} key
 * @returns {Node | string}
 */
function renderCommandValue(value, key) {
    if (isNocAddress(value)) return `(${value.x}, ${value.y}) ${formatHex(value.address)}`;
    if (typeof value === "boolean") return value ? "yes" : "no";
    if (Array.isArray(value)) {
        return element("ol", { className: "command-list", start: 0 }, value.map((item) => element("li", {}, renderCommandValue(item, key))));
    }
    if (value && typeof value === "object") {
        return keyValues(Object.entries(value).map(([name, item]) => [name, renderCommandValue(item, name)]));
    }
    return renderPlainValue(value, key);
}

/**
 * @param {NocCommand | null} command
 * @returns {HTMLElement}
 */
function renderCommand(command) {
    if (!command) return element("span", { className: "faint" }, "none");
    return keyValues(
        Object.entries(command)
            .filter(([key]) => key !== "kind")
            .map(([key, value]) => [key, renderCommandValue(value, key)]),
    );
}

// 1D: one action per hop. 2D: the destination, multicast hop counts, and the two maps' non-empty entries: `y` by row,
// `x` by column.
/**
 * @param {PacketRoute} route
 * @returns {HTMLDListElement}
 */
function renderRoute(route) {
    switch (route.kind) {
        case "route1d":
            return keyValues([["actions", route.actions.join(" → ") || "none"]]);
        case "route2d": {
            /** @type {[string, Node | string][]} */
            const entries = [["dst", route.dst]];
            if (route.mcast !== null) {
                const counts = Object.entries(route.mcast).filter(([, hops]) => hops);
                entries.push(["mcast", counts.length ? counts.map(([direction, hops]) => `${direction} ${hops}`).join(", ") : "none"]);
            }
            for (const [map, axis, rows] of /** @type {const} */ ([["y", "row", route.y], ["x", "column", route.x]])) {
                const written = rows
                    .map((actions, index) => /** @type {[number, ActionBit[]]} */ ([index, actions]))
                    .filter(([, actions]) => actions.length > 0);
                entries.push([map, written.length
                    ? element("span", { className: "stacked" }, written.map(([index, actions]) => element("span", {},
                        element("span", { className: "faint" }, `${axis} ${index}: `), actions.join(", "))))
                    : element("span", { className: "faint" }, "empty")]);
            }
            return keyValues(entries);
        }
        default: {
            /** @type {never} */
            const exhaustive = route;
            return keyValues([["route", renderPlainValue(exhaustive)]]);
        }
    }
}

/**
 * @param {PathNode[] | null} path
 * @returns {string}
 */
function describePathShape(path) {
    if (!path?.length) return "none";
    const childCounts = path.map((_, index) => path.filter((node) => node.from?.parent === index).length);
    const nodes = `${path.length} node${path.length === 1 ? "" : "s"}`;
    return childCounts.some((count) => count > 1)
        ? `a tree of ${nodes}, ${childCounts.filter((count) => count === 0).length} branch ends` : `a chain of ${nodes}`;
}

/**
 * @param {Extract<PathNode, { kind: "hop" }>["action"] | null} action
 * @returns {Node | string}
 */
function formatAction(action) {
    if (action === null) return element("span", { className: "faint" }, "stop");
    return Array.isArray(action) ? (action.length ? action.join(", ") : "empty") : action;
}

// What the hop's router does that the path doesn't act on: directions in the hop's action that aren't live there,
// and forwarding disabled on its receiver. `aside` says why a node has no router to look at.
/**
 * @param {CaptureModel} model
 * @param {PathNode} node
 * @returns {{ router: RouterModel | null, notes: string[], aside: string | null }}
 */
function describeHopRouter(model, node) {
    if (node.kind === "stop") {
        const chip = node.chip ? model.chipsByPath.get(node.chip) ?? null : null;
        return { router: null, notes: [], aside: chip ? null : "no chip" };
    }
    const router = node.router ? model.routersByPath.get(node.router) ?? null : null;
    if (!router) {
        const chip = model.chipsByPath.get(node.chip) ?? null;
        let note = "no chip";
        if (node.router) note = "router not loaded";
        else if (chip) note = "on another rank: decode names only its own rank's routers";
        return { router: null, notes: [], aside: note };
    }
    /** @type {string[]} */
    const notes = [];
    const directions = router.directions?.find((entry) => entry.vc === node.vc);
    if (Array.isArray(node.action) && directions?.live) {
        const notLive = node.action
            .map((bit) => ACTION_BIT_DIRECTIONS[bit])
            .filter(/** @returns {direction is EthChanDirections} */ (direction) => direction !== null && !directions.live.includes(direction));
        if (notLive.length) notes.push(`${notLive.join(", ")} not live here`);
    }
    if (node.vc !== null && router.receivers.some((channel) => channel.vc === `vc${node.vc}` && channel.forwardingDisabled)) {
        notes.push("forwarding disabled: delivers without reading the route");
    }
    return { router, notes, aside: null };
}

// One line per node, under the decoded file's key names, and below it what the node's router is doing: its verdict
// and anything describeHopRouter found. A list rather than a table, so it fits a channel card.
/**
 * @param {CaptureModel} model
 * @param {PathNode[]} path
 * @param {(routerPath: string) => void} onSelectRouter
 * @returns {HTMLOListElement}
 */
function renderPathList(model, path, onSelectRouter) {
    /** @param {string} name @param {Node | string} value */
    const term = (name, value) => element("span", { className: "hop-term" }, element("span", { className: "faint" }, `${name} `), value);
    return element("ol", { className: "hop-list", start: 0 }, path.map((node, index) => {
        const { router, notes, aside } = describeHopRouter(model, node);
        const verdict = router?.verdict;
        const routerPath = node.kind === "hop" ? node.router : null;
        const where = router && routerPath
            ? routerLink(routerPath, onSelectRouter)
            : element("span", {}, routerPath ?? node.chip ?? "no chip");
        const problem = Boolean(node.end && node.end !== "delivered");
        return element("li", { className: problem ? "path-problem" : "" },
            element("span", { className: "hop-index" }, `#${index}`),
            element("div", { className: "hop-body" },
                element("div", { className: "hop-line" },
                    element("b", {}, where),
                    node.kind === "hop" ? term("vc", node.vc === null ? "—" : String(node.vc)) : null,
                    node.from ? term("from", `#${node.from.parent} via ${node.from.via}`) : term("parent", "none"),
                    node.kind === "hop" && node.reads ? term("reads", node.reads) : null,
                    term("action", formatAction(node.kind === "hop" ? node.action : null)),
                    node.kind === "hop" && node.delivers ? element("span", { className: "hop-tag" }, "delivers") : null,
                    node.end ? element("span", { className: problem ? "hop-tag problem" : "hop-tag", title: PATH_END_NOTES[node.end] },
                        `end: ${node.end.replaceAll("_", " ")}`) : null),
                element("div", { className: "hop-notes" },
                    verdict ? element("span", { className: `verdict-dot verdict-${verdict}` }) : null,
                    verdict ? ` ${verdict.replaceAll("_", " ")}` : "",
                    aside ? element("span", { className: "faint" }, aside) : null,
                    notes.length ? element("span", { className: "hop-warning" }, `${verdict ? " · " : ""}${notes.join(" · ")}`) : null)));
    }));
}

/**
 * @param {string} path
 * @param {(routerPath: string) => void} onSelectRouter
 * @returns {HTMLButtonElement}
 */
function routerLink(path, onSelectRouter) {
    const button = element("button", { type: "button", className: "link-button" }, shortRouterPath(path));
    button.addEventListener("click", () => onSelectRouter(path));
    return button;
}

// Where a channel's headers go, counted over every slot written: the router that reads each packet next, what it
// does there, and where the packet goes after it. `slotHeaders` is the channel's, one { header, path } or null a slot.
/**
 * @param {CaptureModel} model
 * @param {(SlotHeaderModel | null)[]} slotHeaders
 * @param {(routerPath: string) => void} onSelectRouter
 * @returns {HTMLDivElement | null}
 */
export function renderHeaderSummary(model, slotHeaders, onSelectRouter) {
    const written = slotHeaders.filter(/** @returns {slot is SlotHeaderModel} */ (slot) => slot !== null);
    if (!written.length) return null;
    /** @type {Map<string, { first: PathNode | null, action: string, then: string, count: number }>} */
    const groups = new Map();
    for (const slotHeader of written) {
        const path = slotHeader.path ?? [];
        const first = path[0] ?? null;
        const children = path.filter((node) => node.from?.parent === 0);
        const then = children.length
            ? children.map((node) => {
                const routerPath = node.kind === "hop" ? node.router : null;
                return shortRouterPath(routerPath) || node.chip || node.end?.replaceAll("_", " ") || "stop";
            }).join(", ")
            : first?.end?.replaceAll("_", " ") ?? "—";
        const action = first
            ? (first.kind === "hop" ? (Array.isArray(first.action) ? first.action.join(", ") : first.action) : "stop")
            : "—";
        const firstId = first ? (first.kind === "hop" ? first.router ?? first.chip : first.chip) : null;
        const key = `${firstId}|${action}|${then}`;
        let entry = groups.get(key);
        if (!entry) {
            entry = { first, action, then, count: 0 };
            groups.set(key, entry);
        }
        entry.count += 1;
    }
    const rows = [...groups.values()].sort((first, second) => second.count - first.count);
    return element("div", { className: "header-summary" },
        element("p", { className: "column-title" }, "Where the headers go"),
        element("table", { className: "data-table summary-table" },
            element("thead", {}, element("tr", {}, ["Slots", "Read next by", "Action there", "Then"].map((name) => element("th", { scope: "col" }, name)))),
            element("tbody", {}, rows.map((row) => {
                const firstRouter = row.first?.kind === "hop" ? row.first.router : null;
                return element("tr", {},
                    element("td", {}, String(row.count)),
                    element("td", {}, firstRouter && model.routersByPath.has(firstRouter)
                        ? routerLink(firstRouter, onSelectRouter)
                        : shortRouterPath(firstRouter) || row.first?.chip || "—"),
                    element("td", {}, row.action),
                    element("td", {}, row.then));
            }))),
        element("p", { className: "hint" },
            `${written.length} of ${slotHeaders.length} slots have a header; the rest were never written. Each is the last header written to its slot.`));
}
