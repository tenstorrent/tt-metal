# SPDX-License-Identifier: Apache-2.0
"""One record per completed sampled decode. Words are transferred in the existing token readback."""

MASK = (1 << 32) - 1


def observe(stream, submitted, count, words):
    if not 1 <= count <= 16 or words.numel() != 32:
        raise ValueError("Expected one padded token page")
    magic, begin, batch, b_inv, end, e_inv = (int(x) & MASK for x in words.flatten()[24:30].tolist())
    if (
        magic != 0x4E454D4F
        or batch != 1 << (count - 1).bit_length()
        or (begin ^ b_inv) != MASK
        or (end ^ e_inv) != MASK
    ):
        raise ValueError(f"Damaged hardware clock record, batch {batch} requested {count}")
    stream.write(f"{submitted} {batch} {begin} {end}\n")


CYCLES_PER_MS = 1_350_000


def records(path):
    if not path.exists():
        return None
    data = {}
    with path.open() as stream:
        for line in stream:
            start, batch, begin, end = map(int, line.split())
            if (
                start <= 0
                or start in data
                or batch not in (1, 2, 4, 8, 16)
                or not 0 <= begin <= MASK
                or not 0 <= end <= MASK
                or begin == end
            ):
                raise ValueError(f"Invalid device timing record at {start}")
            data[start] = (batch, begin, end)
    return data


def interval(data, counter, p, r):
    # Only same-bucket, consecutive, sampled steps. Join by submission,
    # because an aborted request can leave no corresponding readback.
    a = data.get(p["start_ns"])
    b = data.get(r["start_ns"])
    batch = 1 << (p["bucket"] - 1).bit_length()
    if any(row and row[0] != batch for row in (a, b)):
        raise ValueError("Inconsistent physical batch in device timing log")
    counter["eligible"] += 1
    if a is None or b is None:
        counter["missing"] += 1
        return
    delta = r["start_ns"] - p["start_ns"]
    if delta >= 3_000_000_000:
        counter["censored"] += 1
        return
    span = (a[2] - a[1]) & MASK
    cadence = (b[1] - a[1]) & MASK
    if span > cadence:
        raise ValueError("Device step extends beyond next lookup")
    counter["steps"] += 1
    counter["submitted_ns"] += delta
    counter["device_cycles"] += span
    counter["cadence_cycles"] += cadence


def summarize(counter):
    n = counter["steps"]
    return dict(
        eligible=counter["eligible"],
        steps=n,
        missing=counter["missing"],
        censored=counter["censored"],
        submitted_ms=counter["submitted_ns"] / n / 1e6 if n else None,
        cadence_ms=counter["cadence_cycles"] / n / CYCLES_PER_MS if n else None,
        device_ms=counter["device_cycles"] / n / CYCLES_PER_MS if n else None,
        between_ms=(counter["cadence_cycles"] - counter["device_cycles"]) / n / CYCLES_PER_MS if n else None,
    )
