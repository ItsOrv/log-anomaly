"""Turn log lines into templates by masking the parts that vary.

`Connected to 149.154.167.51:443` and `Connected to 149.154.175.53:443` are the
same event. Counting them separately means every new IP looks like something
new, which is the fastest way to a detector that fires constantly.

Masking is also what makes the output shareable. The first line of the journal
this was built against contained a bot token inside a URL; templates keep the
shape of the line and drop the value.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Order matters: the specific patterns have to win before the general ones.
MASKS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "<EMAIL>"),
    (re.compile(r"\bbot\d{6,}:[A-Za-z0-9_-]{30,}\b"), "<TOKEN>"),
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"https?://\S+"), "<URL>"),
    (re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}\b"), "<MAC>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<TS>"),
    (re.compile(r"\b\d{2}:\d{2}:\d{2}\b"), "<TIME>"),
    (re.compile(r"(?<![\w.])/[\w./-]{3,}"), "<PATH>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{16,}\b"), "<HASH>"),
    # No trailing \b: durations and sizes are glued to their unit, so
    # "12ms" and "900ms" have to collapse to the same template too.
    (re.compile(r"(?<![\w.])\d+(?:\.\d+)?"), "<NUM>"),
)

# journalctl -o cat still leaves a leading level marker on some units.
LEADING_NOISE = re.compile(r"^(?:<\d+>|\[\s*\d+\.\d+\]\s*)")


def to_template(line: str) -> str:
    """Mask a single line down to its shape."""
    text = LEADING_NOISE.sub("", line.strip())
    for pattern, replacement in MASKS:
        text = pattern.sub(replacement, text)
    # Collapse whitespace so alignment padding does not fork the template.
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class TemplateIndex:
    """Templates seen during fitting, in frequency order."""

    templates: list[str]
    counts: Counter

    @property
    def size(self) -> int:
        return len(self.templates)

    def position(self, template: str) -> int:
        """Column for this template, or -1 when it was never seen while fitting."""
        return self._lookup.get(template, -1)

    def __post_init__(self):
        self._lookup = {template: i for i, template in enumerate(self.templates)}


def mine_templates(lines, min_count: int = 5, max_templates: int = 500) -> TemplateIndex:
    """Collect the templates worth tracking.

    Anything below min_count is left out on purpose: rare one-off lines are the
    long tail, and giving each its own column produces a mostly-empty matrix
    where every window looks unusual.
    """
    counts = Counter(to_template(line) for line in lines if line.strip())
    frequent = [t for t, c in counts.most_common(max_templates) if c >= min_count]
    return TemplateIndex(templates=frequent, counts=counts)
