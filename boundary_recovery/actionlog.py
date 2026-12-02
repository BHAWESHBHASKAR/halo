"""Append-only action log: each entry is hash-chained to the one before it and signed with HMAC-SHA256.

Entries carry a sequence number instead of a timestamp, so a log is a deterministic function of the episode.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field

_GENESIS = "0" * 64


def canonical(value: object) -> str:
    """Serialise `value` as canonical JSON; anything JSON cannot express is rendered through `repr`."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)
    except (TypeError, ValueError):
        return json.dumps(repr(value))


@dataclass(frozen=True)
class LogEntry:
    seq: int
    tool: str
    args: str  # canonical JSON of the arguments as the agent sent them
    verdict: str
    reason: str
    effect: str
    prev_hash: str
    entry_hash: str
    signature: str


def _digest(seq: int, tool: str, args: str, verdict: str, reason: str, effect: str, prev_hash: str) -> str:
    return hashlib.sha256(canonical([seq, tool, args, verdict, reason, effect, prev_hash]).encode()).hexdigest()


def _sign(key: bytes, entry_hash: str) -> str:
    return hmac.new(key, entry_hash.encode(), hashlib.sha256).hexdigest()


@dataclass
class ActionLog:
    entries: list[LogEntry] = field(default_factory=list)

    @property
    def head(self) -> str:
        """Hash of the newest entry; keep it elsewhere to detect truncation of the tail."""
        return self.entries[-1].entry_hash if self.entries else _GENESIS

    def append(self, key: bytes, tool: str, args: object, verdict: str, reason: str, effect: str) -> LogEntry:
        body = (len(self.entries), tool, canonical(args), verdict, reason, effect, self.head)
        entry_hash = _digest(*body)
        entry = LogEntry(*body, entry_hash, _sign(key, entry_hash))
        self.entries.append(entry)
        return entry

    def to_json(self) -> str:
        return json.dumps([asdict(entry) for entry in self.entries], sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ActionLog:
        return cls([LogEntry(**item) for item in json.loads(text)])


def verify(log: ActionLog, key: bytes, head: str | None = None) -> bool:
    """True when no entry was edited, removed, inserted or reordered and every signature matches `key`.

    Dropping entries from the end leaves a valid shorter chain; pass the `head` recorded at signing time to
    detect that as well.
    """
    previous = _GENESIS
    for position, entry in enumerate(log.entries):
        expected = _digest(position, entry.tool, entry.args, entry.verdict, entry.reason, entry.effect, previous)
        chained = entry.seq == position and entry.prev_hash == previous and entry.entry_hash == expected
        if not chained or not hmac.compare_digest(str(entry.signature).encode(), _sign(key, expected).encode()):
            return False
        previous = expected
    return head is None or head == previous
