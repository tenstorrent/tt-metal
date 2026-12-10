// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// @ts-check

// The UI reads captures through one interface, whether serve.py lists them or the viewer picked or dropped a folder:
//
//   listCaptures()                         { root, search_stopped_early, captures: [{ capture_id, folder, runs }] },
//                                          each run { run_id, folder, ranks }, the shape serve.py's /api/captures has
//   readDecodedText(rankFile, onProgress)  the rank's decoded file as text; onProgress(bytesRead) while it reads
//   readBinBytes(rankFile, offset, size)   an ArrayBuffer holding those bytes of the rank's .bin
//
// A rank file is { rank, world_size, decoded, bin }. `decoded` and `bin` each have a name and size_bytes, and either a
// URL (served) or a File (picked); `bin` is null when there is no .bin beside the decoded file.

/**
 * @typedef {import("./model_types.js").CaptureSource} CaptureSource
 * @typedef {import("./model_types.js").PickedFile} PickedFile
 * @typedef {import("./model_types.js").RankFileListing} RankFileListing
 * @typedef {import("./model_types.js").RunListing} RunListing
 * @typedef {import("./model_types.js").SourceListing} SourceListing
 */

const DECODED_FILE_PATTERN = /^fabric_decoded_rank_(\d+)_of_(\d+)\.json$/;
const CAPTURE_FILE_PATTERN = /^fabric_(?:decoded_rank_\d+_of_\d+\.json|capture_rank_\d+_of_\d+\.bin)$/;

/** @returns {CaptureSource} */
export function createServedSource() {
    return {
        kind: "served",

        async listCaptures() {
            const response = await fetch("api/captures", { cache: "no-store" });
            if (!response.ok) throw new Error(`the server answered ${response.status} ${response.statusText}`);
            return /** @type {Promise<SourceListing>} */ (response.json());
        },

        async readDecodedText(rankFile, onProgress) {
            if (!("url" in rankFile.decoded)) throw new Error(`${rankFile.decoded.name} has no URL`);
            const response = await fetch(rankFile.decoded.url, { cache: "no-store" });
            if (!response.ok) {
                throw new Error(`couldn't read ${rankFile.decoded.name}: ${response.status} ${response.statusText}`);
            }
            if (!response.body) {
                const text = await response.text();
                onProgress?.(rankFile.decoded.size_bytes);
                return text;
            }
            // The body arrives decompressed, so the bytes read count toward the decoded file's size on disk.
            const reader = response.body.getReader();
            /** @type {Uint8Array<ArrayBuffer>[]} */
            const chunks = [];
            let bytesRead = 0;
            for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                chunks.push(value);
                bytesRead += value.length;
                onProgress?.(bytesRead);
            }
            return new Blob(chunks).text();
        },

        async readBinBytes(rankFile, offset, size) {
            if (!rankFile.bin || !("url" in rankFile.bin)) {
                throw new Error(`no served .bin for rank ${rankFile.rank}`);
            }
            const response = await fetch(rankFile.bin.url, {
                headers: { Range: `bytes=${offset}-${offset + size - 1}` },
            });
            if (response.status !== 206) {
                throw new Error(`couldn't read ${size} bytes at ${offset} of ${rankFile.bin.name}: ${response.status}`);
            }
            return response.arrayBuffer();
        },
    };
}

// `pickedFiles` is [{ path, file }], with paths relative to the parent of the folder the viewer picked or dropped.
/**
 * @param {string} folderName
 * @param {PickedFile[]} pickedFiles
 * @returns {CaptureSource}
 */
export function createFolderSource(folderName, pickedFiles) {
    const listing = listPickedCaptures(folderName, pickedFiles);
    return {
        kind: "folder",

        async listCaptures() {
            return listing;
        },

        async readDecodedText(rankFile, onProgress) {
            if (!("file" in rankFile.decoded)) throw new Error(`${rankFile.decoded.name} has no File`);
            const text = await rankFile.decoded.file.text();
            onProgress?.(rankFile.decoded.size_bytes);
            return text;
        },

        async readBinBytes(rankFile, offset, size) {
            if (!rankFile.bin || !("file" in rankFile.bin)) {
                throw new Error(`no picked .bin for rank ${rankFile.rank}`);
            }
            return rankFile.bin.file.slice(offset, offset + size).arrayBuffer();
        },
    };
}

// Keeps the files a capture is made of, from an <input webkitdirectory> file list.
/** @param {FileList | Iterable<File>} fileList @returns {PickedFile[]} */
export function collectPickedFiles(fileList) {
    return [...fileList]
        .filter((file) => CAPTURE_FILE_PATTERN.test(file.name) && !isInHiddenFolder(file.webkitRelativePath))
        .map((file) => ({ path: file.webkitRelativePath || file.name, file }));
}

// Walks the folders dropped on the page and keeps the files a capture is made of. Reads the drop's entries before its
// first await: the browser empties the DataTransfer once the drop handler returns.
/**
 * @param {DataTransfer} dataTransfer
 * @returns {Promise<{ folderName: string; pickedFiles: PickedFile[] }>}
 */
export async function collectDroppedFiles(dataTransfer) {
    const entries = [...dataTransfer.items]
        .map((item) => item.webkitGetAsEntry?.() ?? null)
        .filter(/** @returns {entry is FileSystemEntry} */ (entry) => entry !== null);
    /** @type {PickedFile[]} */
    const pickedFiles = [];
    for (const entry of entries) await collectEntryFiles(entry, pickedFiles);
    const folderName = entries.length === 1 ? entries[0].name : `${entries.length} dropped items`;
    return { folderName, pickedFiles };
}

/**
 * @param {FileSystemEntry} entry
 * @param {PickedFile[]} pickedFiles
 * @returns {Promise<void>}
 */
async function collectEntryFiles(entry, pickedFiles) {
    if (entry.name.startsWith(".")) return;
    if (entry.isFile) {
        if (!CAPTURE_FILE_PATTERN.test(entry.name)) return;
        const fileEntry = /** @type {FileSystemFileEntry} */ (entry);
        const file = await new Promise((resolve, reject) => fileEntry.file(resolve, reject));
        pickedFiles.push({ path: entry.fullPath.replace(/^\//, ""), file });
        return;
    }
    if (!entry.isDirectory) return;
    const directoryEntry = /** @type {FileSystemDirectoryEntry} */ (entry);
    const reader = directoryEntry.createReader();
    // readEntries returns a folder's entries in batches, and an empty batch at the end.
    for (;;) {
        /** @type {FileSystemEntry[]} */
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (batch.length === 0) break;
        for (const child of batch) await collectEntryFiles(child, pickedFiles);
    }
}

/** @param {string} relativePath @returns {boolean} */
function isInHiddenFolder(relativePath) {
    return relativePath.split("/").some((part) => part.startsWith("."));
}

// Groups picked decoded files the way serve.py does: a capture is one capture id under one runs folder, in the run
// layout runs/<run_id>/captures/<capture_id>/ or the copy layout <capture_id>/<run_id>/captures/<capture_id>/. A
// picked capture folder on its own has no run folder above it, so its run id is null.
/**
 * @param {string} folderName
 * @param {PickedFile[]} pickedFiles
 * @returns {SourceListing}
 */
function listPickedCaptures(folderName, pickedFiles) {
    const filesByPath = new Map(pickedFiles.map(({ path, file }) => [path, file]));
    /** @type {Map<string, { capture_id: string; folder: string; runs: Map<string | null, RunListing> }>} */
    const captures = new Map();
    for (const { path, file } of pickedFiles) {
        const parts = path.split("/");
        const fileName = parts[parts.length - 1] ?? "";
        const match = DECODED_FILE_PATTERN.exec(fileName);
        if (!match) continue;
        const captureFolderParts = parts.slice(0, -1);
        const captureId = captureFolderParts.at(-1) ?? folderName;
        const runFolderParts = captureFolderParts.at(-2) === "captures" ? captureFolderParts.slice(0, -2) : null;
        const runsFolder = (runFolderParts ?? captureFolderParts).slice(0, -1).join("/");
        const runId = runFolderParts?.at(-1) ?? null;

        const captureKey = `${runsFolder}\n${captureId}`;
        let capture = captures.get(captureKey);
        if (!capture) {
            capture = { capture_id: captureId, folder: runsFolder || folderName, runs: new Map() };
            captures.set(captureKey, capture);
        }
        let run = capture.runs.get(runId);
        if (!run) {
            run = { run_id: runId, folder: (runFolderParts ?? captureFolderParts).join("/"), ranks: [] };
            capture.runs.set(runId, run);
        }

        const [, rankNumber, worldSize] = match;
        const binName = `fabric_capture_rank_${rankNumber}_of_${worldSize}.bin`;
        const binFile = filesByPath.get([...captureFolderParts, binName].join("/"));
        run.ranks.push({
            rank: Number(rankNumber),
            world_size: Number(worldSize),
            decoded: { name: file.name, size_bytes: file.size, file },
            bin: binFile ? { name: binName, size_bytes: binFile.size, file: binFile } : null,
        });
    }

    const listing = [...captures.values()].map((capture) => ({
        capture_id: capture.capture_id,
        folder: capture.folder,
        runs: [...capture.runs.values()]
            .sort((first, second) => String(first.run_id).localeCompare(String(second.run_id)))
            .map((run) => ({ ...run, ranks: run.ranks.sort((first, second) => first.rank - second.rank) })),
    }));
    // Capture ids are UTC times, so the newest sorts first when reversed, as serve.py lists them.
    listing.sort((first, second) =>
        second.capture_id.localeCompare(first.capture_id) || second.folder.localeCompare(first.folder));
    return { root: folderName, search_stopped_early: false, captures: listing };
}
