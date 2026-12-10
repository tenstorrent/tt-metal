// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// Reads and checks every rank's decoded file of one run of a capture. A problem that makes the capture unreadable
// throws a CaptureLoadError; one that only limits what can be shown is returned as a warning.

import { describeDecodedFile } from "./capture_model.js";
import { formatCount } from "./format.js";

/**
 * @typedef {import("./decoded_types.js").DecodedFile} DecodedFile
 * @typedef {import("./model_types.js").BinStatus} BinStatus
 * @typedef {import("./model_types.js").CaptureListing} CaptureListing
 * @typedef {import("./model_types.js").CaptureSource} CaptureSource
 * @typedef {import("./model_types.js").DescribedDecodedFile} DescribedDecodedFile
 * @typedef {import("./model_types.js").LoadProgress} LoadProgress
 * @typedef {import("./model_types.js").LoadedCapture} LoadedCapture
 * @typedef {import("./model_types.js").LoadedRank} LoadedRank
 * @typedef {import("./model_types.js").RankFileListing} RankFileListing
 * @typedef {import("./model_types.js").RunListing} RunListing
 */

export const READABLE_DECODED_VERSION = 1;

export class CaptureLoadError extends Error {}

// Returns { captureListing, run, ranks, missingRankNumbers, warnings }. Each rank is { number, rankFile, decoded, bin },
// where bin is { readable, reason }: raw bytes are read from the rank's .bin only when it is readable.
// reportProgress({ rankFile, step, bytesDone, totalBytes }) is called while the files are read and parsed.
/**
 * @param {CaptureSource} source
 * @param {CaptureListing} captureListing
 * @param {RunListing} run
 * @param {(progress: LoadProgress) => void} [reportProgress]
 * @returns {Promise<LoadedCapture>}
 */
export async function loadCapture(source, captureListing, run, reportProgress) {
    const worldSizes = new Set(run.ranks.map((rankFile) => rankFile.world_size));
    if (worldSizes.size !== 1) {
        throw new CaptureLoadError(
            `The folder holds rank files of different world sizes (${[...worldSizes].join(", ")}), from more than one run.`);
    }
    const [worldSize] = worldSizes;
    const foundRankNumbers = new Set(run.ranks.map((rankFile) => rankFile.rank));
    /** @type {number[]} */
    const missingRankNumbers = [];
    for (let rankNumber = 1; rankNumber <= worldSize; rankNumber++) {
        if (!foundRankNumbers.has(rankNumber)) missingRankNumbers.push(rankNumber);
    }

    const totalBytes = run.ranks.reduce((total, rankFile) => total + rankFile.decoded.size_bytes, 0);
    let bytesBeforeThisRank = 0;
    /** @type {LoadedRank[]} */
    const ranks = [];
    for (const rankFile of run.ranks) {
        /** @param {"reading" | "parsing"} step @param {number} bytesDone */
        const report = (step, bytesDone) => reportProgress?.({ rankFile, step, bytesDone, totalBytes });
        report("reading", bytesBeforeThisRank);
        /** @type {string} */
        let text;
        try {
            text = await source.readDecodedText(rankFile, (bytesRead) => report("reading", bytesBeforeThisRank + bytesRead));
        } catch (error) {
            throw new CaptureLoadError(`Couldn't read ${rankFile.decoded.name}: ${errorMessage(error)}`);
        }
        report("parsing", bytesBeforeThisRank + rankFile.decoded.size_bytes);
        await waitForPaint();
        /** @type {unknown} */
        let parsed;
        try {
            parsed = JSON.parse(text);
        } catch (error) {
            throw new CaptureLoadError(`${rankFile.decoded.name} isn't valid JSON: ${errorMessage(error)}`);
        }
        const described = describeDecodedFile(parsed);
        checkDecodedFile(rankFile, described);
        ranks.push({
            number: rankFile.rank,
            rankFile,
            decoded: /** @type {DecodedFile} */ (parsed),
            captureId: described.captureId,
            bin: checkBin(rankFile, described),
        });
        bytesBeforeThisRank += rankFile.decoded.size_bytes;
    }

    const captureIds = new Set(ranks.map((rank) => rank.captureId));
    if (captureIds.size !== 1) {
        throw new CaptureLoadError(
            `The ranks come from different captures (${[...captureIds].join(", ")}). Each rank of a run must be from the same capture.`);
    }

    /** @type {string[]} */
    const warnings = [];
    if (missingRankNumbers.length > 0) {
        warnings.push(
            missingRankNumbers.length === 1
                ? `Rank ${missingRankNumbers[0]} of ${worldSize} is missing, so the chips it owns show without routers.`
                : `Ranks ${missingRankNumbers.join(", ")} of ${worldSize} are missing, so the chips they own show without routers.`);
    }
    for (const rank of ranks) {
        if (!rank.bin.readable) warnings.push(`Rank ${rank.number}: ${rank.bin.reason}, so its raw bytes can't be shown.`);
    }
    return { captureListing, run, ranks, missingRankNumbers, warnings };
}

/**
 * @param {RankFileListing} rankFile
 * @param {DescribedDecodedFile} described
 */
function checkDecodedFile(rankFile, described) {
    const name = rankFile.decoded.name;
    if (described.fileKind !== "fabric_decoded") {
        throw new CaptureLoadError(`${name} isn't a decoded file: its file_kind is ${JSON.stringify(described.fileKind)}.`);
    }
    if (described.decodedVersion !== READABLE_DECODED_VERSION) {
        throw new CaptureLoadError(
            `${name} has decoded_version ${described.decodedVersion}, and this UI reads version ${READABLE_DECODED_VERSION}.`);
    }
    // File names number ranks from 1; mpi_rank numbers them from 0.
    if (described.worldSize !== rankFile.world_size || described.mpiRank !== rankFile.rank - 1) {
        throw new CaptureLoadError(
            `${name} says it is mpi_rank ${described.mpiRank} of world size ${described.worldSize}, ` +
            "which doesn't match its name.");
    }
}

/**
 * @param {RankFileListing} rankFile
 * @param {DescribedDecodedFile} described
 * @returns {BinStatus}
 */
function checkBin(rankFile, described) {
    const expected = described.bin;
    if (!expected) return { readable: false, reason: "the decoded file doesn't name its .bin" };
    if (!rankFile.bin || rankFile.bin.name !== expected.file) {
        return { readable: false, reason: `${expected.file} isn't beside the decoded file` };
    }
    if (rankFile.bin.size_bytes !== expected.sizeBytes) {
        return {
            readable: false,
            reason: `${expected.file} is ${formatCount(rankFile.bin.size_bytes, "byte")}, and decode read ${formatCount(expected.sizeBytes, "byte")}`,
        };
    }
    return { readable: true, reason: null };
}

/** @param {unknown} error @returns {string} */
function errorMessage(error) {
    return error instanceof Error ? error.message : String(error);
}

// Lets the browser show the latest progress before a long synchronous step such as JSON.parse. A tab in the background
// gets no animation frames, so the timeout lets loading go on there.
/** @returns {Promise<void>} */
function waitForPaint() {
    if (typeof requestAnimationFrame !== "function") return Promise.resolve();
    return new Promise((resolve) => {
        requestAnimationFrame(() => setTimeout(resolve));
        setTimeout(resolve, 100);
    });
}
