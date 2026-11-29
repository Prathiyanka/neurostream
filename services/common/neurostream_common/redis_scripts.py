"""Exact loss counting for consumers of a capped Redis stream (workers, API persister).

``XADD ... MAXLEN`` trims the oldest entries whether or not a consumer read them. A
consumer group's ``entries-read`` is a *logical position* in everything ever added
(verified on Redis 7.4): a read that jumps over trimmed entries advances it by more than
the number of entries delivered. So reading the position, reading entries and reading the
position again *atomically* gives, exactly, how many entries were trimmed unread:

    skipped = entries_read(after) - entries_read(before) - delivered

Atomicity comes from a MULTI/EXEC transaction (Redis runs it with nothing in between).
The first version used a Lua script for this; measured, moving ~100 KB window jobs through
Lua cost about 350 us per job, 10x a plain XREADGROUP, and that time blocks Redis's single
thread. The transaction returns the entries directly and was 4.7x cheaper at a batch of 4.
(The skipped count is then written by a separate command right after the read; a consumer
that crashed in that sub-millisecond gap would leave those few entries uncounted.)
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def group_info(groups: Sequence[dict[Any, Any]], group: str) -> dict[str, Any]:
    """The ``XINFO GROUPS`` entry for ``group`` (keys normalized to str)."""
    for g in groups:
        info = {(k.decode() if isinstance(k, bytes) else k): v for k, v in g.items()}
        name = info.get("name")
        if (name.decode() if isinstance(name, bytes) else name) == group:
            return info
    raise LookupError(f"NOGROUP no group {group}")


def skipped_and_last_id(
    before: Sequence[dict[Any, Any]], after: Sequence[dict[Any, Any]], group: str, delivered: int
) -> tuple[int, str]:
    """From the two XINFO GROUPS replies around a read: (entries trimmed unread, the group's
    last-delivered id)."""
    b, a = group_info(before, group), group_info(after, group)
    skipped = int(a.get("entries-read") or 0) - int(b.get("entries-read") or 0) - delivered
    last = a.get("last-delivered-id") or "0-0"
    return max(0, skipped), last.decode() if isinstance(last, bytes) else str(last)
