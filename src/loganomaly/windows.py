"""Group lines into windows and count which templates appear in each.

Windows are a fixed number of lines rather than a fixed span of time. Log
volume swings by orders of magnitude between a quiet night and a deploy, and
time windows make the model spend its capacity learning that rather than
learning which events go together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .templates import TemplateIndex, to_template


@dataclass(frozen=True)
class WindowSpec:
    size: int = 200
    stride: int = 100

    def __post_init__(self):
        if self.size < 2:
            raise ValueError("size must be at least 2")
        if self.stride < 1:
            raise ValueError("stride must be at least 1")


def vectorise(lines, index: TemplateIndex, spec: WindowSpec | None = None):
    """Return (counts, unknown_rate) per window.

    The extra `unknown_rate` column is the share of lines in the window whose
    template was never seen during fitting. A genuinely new kind of message has
    no column of its own, so without this it would be invisible — and a burst of
    unfamiliar lines is the single most useful thing in the whole feature set.
    """
    spec = spec or WindowSpec()
    lines = [line for line in lines if line.strip()]
    if len(lines) < spec.size:
        raise ValueError(f"need at least {spec.size} lines, got {len(lines)}")

    templates = [to_template(line) for line in lines]
    positions = np.array([index.position(template) for template in templates])

    rows = []
    for start in range(0, len(lines) - spec.size + 1, spec.stride):
        chunk = positions[start: start + spec.size]
        counts = np.zeros(index.size + 1, dtype=np.float32)

        known = chunk[chunk >= 0]
        if len(known):
            np.add.at(counts, known, 1.0)
        counts[-1] = float((chunk < 0).sum())
        rows.append(counts / spec.size)

    return np.asarray(rows, dtype=np.float32)
