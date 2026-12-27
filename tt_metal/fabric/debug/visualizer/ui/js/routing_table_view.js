// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// A router's routing table, routing_l1_info_t, as decode interprets it, shown as text. state_manager is the router's
// own; everything else is the chip's, written once per copy in decoded.chips[<chip>].routing, so every router that
// shares a copy shows the same tables. Only the parts this fabric config fills are shown.

import { element, formatCount } from "./format.js";

/**
 * @typedef {import("./decoded_types.js").ActionVectors2d} ActionVectors2d
 * @typedef {import("./decoded_types.js").AxisCode2d} AxisCode2d
 * @typedef {import("./decoded_types.js").ChipRoutingAnalysis} ChipRoutingAnalysis
 * @typedef {import("./decoded_types.js").ChipRoutingIdentity} ChipRoutingIdentity
 * @typedef {import("./decoded_types.js").EthChanDirections} EthChanDirections
 * @typedef {import("./decoded_types.js").McastTreeEdge} McastTreeEdge
 * @typedef {import("./decoded_types.js").McastTrees2d} McastTrees2d
 * @typedef {import("./decoded_types.js").PathTable1d} PathTable1d
 * @typedef {import("./decoded_types.js").RoutingTableCopyAnalysis} RoutingTableCopyAnalysis
 *
 * @typedef {import("./model_types.js").CaptureModel} CaptureModel
 * @typedef {import("./model_types.js").DirectionEntry} DirectionEntry
 * @typedef {import("./model_types.js").L1RegionModel} L1RegionModel
 * @typedef {import("./model_types.js").RouterModel} RouterModel
 */

/** @type {Record<Exclude<EthChanDirections, "count">, string>} */
const ARROWS = { east: "→", west: "←", north: "↑", south: "↓", z: "⊙" };

/**
 * @param {string} path
 * @param {(routerPath: string) => void} onSelectRouter
 * @param {string} text
 * @returns {HTMLButtonElement}
 */
function routerButton(path, onSelectRouter, text) {
    const button = element("button", { type: "button", className: "link-button" }, text);
    button.addEventListener("click", () => onSelectRouter(path));
    return button;
}

// A direction by name, with an arrow for the four planar ones. The kernel's magic values read as faint.
/**
 * @param {DirectionEntry | AxisCode2d | null | undefined} direction
 * @returns {HTMLSpanElement}
 */
function renderDirection(direction) {
    if (!direction) return element("span", { className: "faint" }, "—");
    if (direction === "stop") return element("span", { className: "faint" }, "stop");
    if (!(direction in ARROWS)) return element("span", { className: "faint" }, direction);
    const arrow = ARROWS[/** @type {keyof typeof ARROWS} */ (direction)];
    return element("span", { className: `direction direction-${direction}` }, `${arrow} ${direction}`);
}

/**
 * @param {string} title
 * @param {string | null} hint
 * @param {...(Node | string | null | undefined | false)} children
 * @returns {HTMLDivElement}
 */
function section(title, hint, ...children) {
    return element("div", { className: "routing-part" },
        element("p", { className: "column-title" }, title),
        hint ? element("p", { className: "hint" }, hint) : null,
        ...children);
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {(routerPath: string) => void} onSelectRouter
 * @returns {HTMLElement}
 */
export function renderRoutingTable(model, router, onSelectRouter) {
    const area = router.l1Areas.routing_table ?? null;
    const routing = router.chip.routing;
    const copyIndex = router.routingTableCopy;
    const copy = copyIndex === null ? null : routing?.copies[copyIndex] ?? null;
    /** @type {(Node | null)[]} */
    const parts = [renderRouterPart(model, router, area, routing, copyIndex, copy, onSelectRouter)];
    if (copy) {
        const table = copy.table;
        parts.push(renderIdentity(router, table.identity, table.mode.kind));
        parts.push(renderIntraMesh(table.intra_mesh_directions, table.identity.device_id));
        const mode = table.mode;
        switch (mode.kind) {
            case "routing_table1d":
                if (Object.keys(table.inter_mesh_directions).length > 0) {
                    parts.push(renderInterMesh(table.inter_mesh_directions, null, table.identity.mesh_id));
                }
                if (mode.path_table) parts.push(renderPathTable1d(mode.path_table));
                break;
            case "routing_table2d":
                if (Object.keys(table.inter_mesh_directions).length > 0 || Object.keys(mode.exit_nodes).length > 0) {
                    parts.push(renderInterMesh(table.inter_mesh_directions, mode.exit_nodes, table.identity.mesh_id));
                }
                if (mode.action_vectors) parts.push(renderActionVectors(mode.action_vectors, table.identity.mesh_coord));
                if (mode.multicast_trees) parts.push(renderMulticastTrees(mode.multicast_trees));
                break;
            default: {
                /** @type {never} */
                const exhaustive = mode;
                void exhaustive;
            }
        }
    }
    return element("section", { className: "router-section routing-table" },
        element("h3", { className: "section-title" }, "Routing table"),
        element("p", { className: "hint" }, "routing_l1_info_t, as decode reads it. state_manager is this router's own; the rest is the chip's, the same on every router that holds this copy."),
        ...parts);
}

/**
 * @param {CaptureModel} model
 * @param {RouterModel} router
 * @param {L1RegionModel | null} area
 * @param {ChipRoutingAnalysis | null} routing
 * @param {number | null} copyIndex
 * @param {RoutingTableCopyAnalysis | null} copy
 * @param {(routerPath: string) => void} onSelectRouter
 * @returns {HTMLDivElement}
 */
function renderRouterPart(model, router, area, routing, copyIndex, copy, onSelectRouter) {
    const state = router.routerState;
    /** @type {[string, Node | string][]} */
    const rows = [];
    rows.push(["state_manager", state
        ? element("span", {}, `state ${state.state}, command ${state.command}`)
        : element("span", { className: "faint" }, area ? "not read" : "no routing_table area")]);
    if (copy && routing && copyIndex !== null) {
        const copies = routing.copies.length;
        rows.push(["copy", `${copyIndex}${copies > 1 ? ` of ${copies}: the chip's routers don't all hold the same table` : ", the chip's only one"}`]);
        rows.push(["read from", routerButton(copy.read_router, onSelectRouter, copy.read_router.split("/").at(-1) ?? copy.read_router)]);
        const siblings = copy.routers.map((path) => path.split("/").at(-1) ?? path);
        rows.push(["held by", `${formatCount(siblings.length, "router")}: ${siblings.join(", ")}`]);
    } else {
        rows.push(["copy", element("span", { className: "faint" }, "none: this router's table wasn't read")]);
    }
    const chipRouterPaths = new Set(router.chip.routers.map((chipRouter) => chipRouter.path));
    const findings = model.findings.filter((finding) => finding.code.startsWith("routing_table")
        && finding.paths.some((path) => path === router.chip.path || chipRouterPaths.has(path)));
    return section("This router", null,
        element("dl", { className: "key-values routing-facts" }, rows.map(([key, value]) =>
            element("div", {}, element("dt", {}, key), element("dd", {}, value)))),
        findings.length ? element("ul", { className: "routing-findings" }, findings.map((finding) =>
            element("li", { className: `severity-${finding.severity}` }, element("b", {}, finding.code), ` · ${finding.message}`))) : null);
}

// The table's identity beside what the manifest says the chip is.
/**
 * Compares one member of a routing table's identity against the chip's manifest value.
 * In 1D tables, mesh_coord and mesh_shape aren't written and read as zeros; in 2D tables, zeros are a mismatch.
 * @param {number | number[]} value
 * @param {number | number[]} chipValue
 * @param {RoutingTableCopyAnalysis["table"]["mode"]["kind"]} modeKind
 * @returns {{ same: boolean; unwritten: boolean; mismatch: boolean; note: string }}
 */
export function describeIdentityMember(value, chipValue, modeKind) {
    /** @param {number | number[]} item */
    const show = (item) => (Array.isArray(item) ? `[${item.join(", ")}]` : String(item));
    const same = show(chipValue) === show(value);
    // 1D builds don't write the mesh shape or coordinates; they read as zeros.
    const unwritten = modeKind === "routing_table1d" && !same && Array.isArray(value) && value.every((item) => item === 0);
    let note = "";
    if (!same) note = unwritten ? "zero: not written in 1D" : "differs from the chip";
    return { same, unwritten, mismatch: !same && !unwritten, note };
}

/**
 * @param {RouterModel} router
 * @param {ChipRoutingIdentity} identity
 * @param {RoutingTableCopyAnalysis["table"]["mode"]["kind"]} modeKind
 * @returns {HTMLDivElement}
 */
function renderIdentity(router, identity, modeKind) {
    const chip = router.chip;
    /** @type {Record<keyof ChipRoutingIdentity, number | number[]>} */
    const expected = {
        mesh_id: chip.mesh.meshId,
        device_id: chip.chipId,
        mesh_coord: [chip.row, chip.column],
        mesh_shape: [chip.mesh.rows, chip.mesh.columns],
    };
    /** @param {number | number[]} value */
    const show = (value) => (Array.isArray(value) ? `[${value.join(", ")}]` : String(value));
    const keys = /** @type {(keyof ChipRoutingIdentity)[]} */ (Object.keys(expected));
    const rows = keys.map((key) => {
        const value = identity[key];
        const chipValue = expected[key];
        const { mismatch, note } = describeIdentityMember(value, chipValue, modeKind);
        return element("tr", { className: mismatch ? "mismatch" : "" },
            element("th", { scope: "row" }, key), element("td", {}, show(value)),
            element("td", {}, show(chipValue)),
            element("td", { className: "faint" }, note));
    });
    return section("Identity", null, element("table", { className: "data-table routing-identity" },
        element("thead", {}, element("tr", {}, ["Member", "In the table", "The chip", ""].map((name) => element("th", { scope: "col" }, name)))),
        element("tbody", {}, rows)));
}

// The first hop toward each chip of the mesh, one row per destination.
/**
 * @param {(DirectionEntry | null)[]} directions
 * @param {number} ownId
 * @returns {HTMLDivElement}
 */
function renderIntraMesh(directions, ownId) {
    return section("intra_mesh_directions",
        "The direction a packet from this chip leaves by toward each chip of the mesh: what a worker's get_next_hop_router_direction returns. invalid_direction is the chip's own entry, or a destination with no route.",
        element("table", { className: "data-table routing-entries" },
            element("thead", {}, element("tr", {}, element("th", { scope: "col" }, "Destination"), element("th", { scope: "col" }, "First hop"))),
            element("tbody", {}, directions.map((direction, id) => element("tr", {},
                element("th", { scope: "row" }, `C${id}`),
                element("td", {}, renderDirection(direction), id === ownId ? element("span", { className: "faint" }, " · this chip") : null))))));
}

/**
 * @param {Record<string, DirectionEntry | null>} directions
 * @param {Record<string, number> | null} exitNodes
 * @param {number} ownMeshId
 * @returns {HTMLDivElement}
 */
function renderInterMesh(directions, exitNodes, ownMeshId) {
    const meshIds = [...new Set([...Object.keys(directions), ...Object.keys(exitNodes ?? {})])]
        .sort((first, second) => Number(first) - Number(second));
    return section("Across meshes",
        "inter_mesh_directions: the direction toward each destination mesh. exit_nodes (2D): the chip of this mesh a packet leaves from toward it. Entries the host didn't fill are left out.",
        element("table", { className: "data-table" },
            element("thead", {}, element("tr", {}, ["Mesh", "inter_mesh_directions", ...(exitNodes ? ["exit_nodes"] : [])].map((name) => element("th", { scope: "col" }, name)))),
            element("tbody", {}, meshIds.map((meshId) => element("tr", {},
                element("th", { scope: "row" }, `M${meshId}`, Number(meshId) === ownMeshId ? element("span", { className: "faint" }, " · this mesh") : null),
                element("td", {}, renderDirection(directions[meshId])),
                exitNodes ? element("td", {}, exitNodes[meshId] === undefined ? element("span", { className: "faint" }, "—") : `C${exitNodes[meshId]}`) : null)))));
}

// Runs of one action collapsed: forward_only × 3, write_only.
/** @param {string[]} actions @returns {string} */
function compactActions(actions) {
    /** @type {[string, number][]} */
    const runs = [];
    for (const action of actions) {
        const last = runs.at(-1);
        if (last && last[0] === action) last[1] += 1;
        else runs.push([action, 1]);
    }
    return runs.map(([action, count]) => (count > 1 ? `${action} × ${count}` : action)).join(", ");
}

// Each nonzero entry: its index (the distance to its destination), hops (how many actions it holds, at most what its
// words fit) and its actions.
/** @param {PathTable1d} pathTable @returns {HTMLDivElement} */
function renderPathTable1d(pathTable) {
    return section("path_table_1d",
        `The hop actions for a unicast to a chip index hops away, hop 0 first. hops is how many actions the entry holds, at most what its words fit. ${formatCount(pathTable.num_zero_entries, "entry", "entries")} are zero, including index 0, the route to the chip itself.`,
        element("table", { className: "data-table" },
            element("thead", {}, element("tr", {}, ["index", "hops", "actions"].map((name) => element("th", { scope: "col" }, name)))),
            element("tbody", {}, pathTable.entries.map((entry) => element("tr", {},
                element("th", { scope: "row" }, String(entry.index)),
                element("td", {}, String(entry.hops)),
                element("td", { className: "wrap-cell", title: entry.actions.join(", ") }, compactActions(entry.actions)))))));
}

// y[dst_y][cur_y] and x[dst_x][cur_x]: one row per destination, one column per coordinate the packet is at. This
// chip's own column is highlighted: the step it takes itself.
/**
 * @param {ActionVectors2d} actionVectors
 * @param {number[]} meshCoord
 * @returns {HTMLDivElement}
 */
function renderActionVectors(actionVectors, meshCoord) {
    const [ownRow, ownColumn] = meshCoord;
    /**
     * @param {string} name
     * @param {AxisCode2d[][]} rows
     * @param {string} axis
     * @param {number | undefined} ownIndex
     */
    const matrix = (name, rows, axis, ownIndex) => {
        const width = Math.max(0, ...rows.map((row) => row.length));
        return element("div", { className: "table-wrap" }, element("table", { className: "data-table action-matrix" },
            element("thead", {}, element("tr", {}, element("th", { scope: "col" }, `${name}: to ${axis} ↓ · at ${axis} →`),
                Array.from({ length: width }, (_, index) => element("th", { scope: "col", className: index === ownIndex ? "own" : "" }, String(index))))),
            element("tbody", {}, rows.map((row, destination) => element("tr", {},
                element("th", { scope: "row" }, `${axis} ${destination}`),
                row.map((code, current) => element("td", { className: current === ownIndex ? "own" : "" }, renderDirection(code))))))));
    };
    return section("action_vectors",
        "The 2D unicast route. Row: the destination's row (y) or column (x). Column: the row or column the packet is at. Each cell is the way it goes from there; stop means it has reached the destination's row (y, then it follows x) or column (x). The same on every chip of the mesh; this chip's own row and column are highlighted.",
        matrix("y", actionVectors.y, "row", ownRow),
        matrix("x", actionVectors.x, "column", ownColumn));
}

/**
 * @param {McastTrees2d} trees
 * @returns {HTMLDivElement}
 */
function renderMulticastTrees(trees) {
    /**
     * @param {string} name
     * @param {string} axis
     * @param {McastTreeEdge[]} edges
     */
    const tree = (name, axis, edges) => element("div", {},
        element("p", { className: "subtle-title" }, `${name}: ${formatCount(edges.length, "edge")}`),
        edges.length
            ? element("table", { className: "data-table" },
                element("thead", {}, element("tr", {}, ["parent", "direction", "child"].map((key) => element("th", { scope: "col" }, key)))),
                element("tbody", {}, edges.map((edge) => element("tr", {},
                    element("td", {}, `${axis} ${edge.parent}`), element("td", {}, renderDirection(edge.direction)), element("td", {}, `${axis} ${edge.child}`)))))
            : element("p", { className: "hint" }, "none"));
    return section("multicast_trees",
        "This chip's reverse multicast trees, in stored order: to reach a child row (y) or column (x), its parent sends the packet this way.",
        element("div", { className: "tree-columns" }, tree("y", "row", trees.y), tree("x", "column", trees.x)));
}
