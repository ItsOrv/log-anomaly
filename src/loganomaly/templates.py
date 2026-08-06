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
