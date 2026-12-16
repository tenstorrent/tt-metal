// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Minimal ambient declarations for Node's built-in test runner and strict assert module so tsc can typecheck
// tests/tt_metal/tt_fabric/fabric_visualizer/ui/*.mjs without installing @types/node.

declare module "node:test" {
    export default function test(name: string, fn: () => void | Promise<void>): Promise<void>;
}

declare module "node:assert/strict" {
    interface StrictAssert {
        ok(value: unknown, message?: string | Error): asserts value;
        equal<T>(actual: unknown, expected: T, message?: string | Error): asserts actual is T;
        deepEqual<T>(actual: unknown, expected: T, message?: string | Error): asserts actual is T;
        match(value: string, regExp: RegExp, message?: string | Error): void;
        doesNotMatch(value: string, regExp: RegExp, message?: string | Error): void;
        rejects(
            block: (() => Promise<unknown>) | Promise<unknown>,
            error?: RegExp | (new (...args: never[]) => Error) | ((err: unknown) => boolean),
            message?: string | Error,
        ): Promise<void>;
    }
    const assert: StrictAssert;
    export default assert;
}
