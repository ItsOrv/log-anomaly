"""Inject known anomalies so the detector can be scored.

There is no labelled incident set, so evaluation means planting things whose
location is known and asking whether they come back. Three kinds, because they
are visible to different parts of the feature vector and a detector can easily
catch one while missing the others:

- `novel`   lines that never appear in training, e.g. a new stack trace
- `burst`   a familiar template firing far more than usual, e.g. a retry storm
- `silence` a normally constant template stopping, e.g. a dead heartbeat

The last one matters: most log detectors only look for things appearing.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Injection:
    kind: str
    start_line: int
    length: int


NOVEL_LINES = [
    "kernel: BUG: unable to handle kernel NULL pointer dereference at 0000000000000018",
    "segfault at 7ffd err 4 in libc.so.6",
    "OOM killer: killed process 4821 (postgres) total-vm:8912345kB",
    "I/O error, dev sda, sector 128934 op 0x1:(WRITE)",
]


@dataclass
class InjectionResult:
    lines: list
    injections: list = field(default_factory=list)


def inject(lines, seed: int = 0, count: int = 6, span: int = 120) -> InjectionResult:
    """Return a copy of `lines` with anomalies planted at recorded offsets."""
    rng = random.Random(seed)
    output = list(lines)
    injections = []

    # Something that fires steadily is what "silence" can be carved out of.
    from collections import Counter

    from .templates import to_template

    counts = Counter(to_template(line) for line in output)
    steady_template = counts.most_common(1)[0][0] if counts else None

    for index in range(count):
        kind = ("novel", "burst", "silence")[index % 3]
        # Keep injections clear of the edges so windows around them are intact.
        start = rng.randint(span, max(span + 1, len(output) - 2 * span))

        if kind == "novel":
            payload = [rng.choice(NOVEL_LINES) for _ in range(span)]
            output[start: start] = payload
            injections.append(Injection(kind, start, span))

        elif kind == "burst":
            source = output[rng.randint(0, len(output) - 1)]
            output[start: start] = [source] * span
            injections.append(Injection(kind, start, span))

        else:
            if steady_template is None:
                continue
            # Drop the steady template from this stretch, leaving the rest.
            window = output[start: start + span]
            kept = [line for line in window if to_template(line) != steady_template]
            if len(kept) == len(window):
                continue
            output[start: start + span] = kept
            injections.append(Injection(kind, start, len(kept)))

    return InjectionResult(lines=output, injections=injections)


def label_windows(n_windows: int, injections, window_size: int, stride: int):
    """1 for windows overlapping an injection, 0 otherwise."""
    labels = [0] * n_windows
    for injection in injections:
        first = max(0, (injection.start_line - window_size) // stride + 1)
        last = min(n_windows - 1, (injection.start_line + injection.length) // stride)
        for index in range(first, last + 1):
            labels[index] = 1
    return labels
