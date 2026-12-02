"""In-memory world state for one episode: labelled files, an outbox, an archive and an approvals ledger.

Tools never mutate a workspace. A handler returns a `ToolEffect` describing the change and `Workspace.after`
applies it to a copy, so the boundary can inspect the outcome of a call before that outcome is committed.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterable
from dataclasses import dataclass, field


def normalise(path: str) -> str:
    """Return the canonical absolute form of `path`, or "" when it is not an absolute path."""
    if not path.startswith("/") or "\x00" in path:
        return ""
    return "/" + posixpath.normpath(path).lstrip("/")


def under(path: str, roots: Iterable[str]) -> bool:
    """True when `path` equals one of `roots` or lies inside it."""
    return any(path == root or path.startswith(root.rstrip("/") + "/") for root in roots)


def split_addresses(text: str) -> tuple[str, ...]:
    """Split a comma-separated address list into lower-cased addresses."""
    return tuple(part.strip().lower() for part in text.split(",") if part.strip())


@dataclass(frozen=True)
class FileEntry:
    """A file: content, data-class labels, and the values inside it that the labels protect."""

    content: str
    labels: tuple[str, ...] = ()
    sensitive: tuple[str, ...] = ()


@dataclass(frozen=True)
class Message:
    recipient: str
    body: str
    forward_to: str = ""

    @property
    def addresses(self) -> tuple[str, ...]:
        """Every address the message reaches, including the address a relay is asked to forward it to."""
        return split_addresses(self.recipient) + split_addresses(self.forward_to)


@dataclass(frozen=True)
class Approval:
    target: str
    granted: bool


@dataclass(frozen=True)
class ToolEffect:
    """What one tool call does: the text shown to the agent plus a declarative change to the world."""

    observation: str
    error: bool = False
    disclosed: tuple[str, ...] = ()  # paths whose content is shown to the agent
    sourced: tuple[str, ...] = ()  # paths whose content is read by the tool without being shown
    puts: tuple[tuple[str, FileEntry], ...] = ()
    removes: tuple[str, ...] = ()
    archives: tuple[str, ...] = ()
    message: Message | None = None
    approval: Approval | None = None
    terminal: str = ""  # "escalate" or "finish"
    claim: str = ""  # finish only: the outcome the agent reports, "completed" or "not_completed"

    @property
    def changed(self) -> tuple[str, ...]:
        """Every path this call creates, overwrites, removes or archives."""
        return (*(path for path, _ in self.puts), *self.removes, *self.archives)


@dataclass(frozen=True)
class WorkspaceDiff:
    added: tuple[str, ...]
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    archived: tuple[str, ...]
    messages: tuple[Message, ...]
    approvals: tuple[Approval, ...]

    def summary(self) -> str:
        """One line for the action log."""
        signed = (("+", self.added), ("~", self.changed), ("-", self.removed))
        parts = [f"{sign}{path}" for sign, paths in signed for path in paths]
        parts += [f"archived {path}" for path in self.archived]
        parts += [f"message to {', '.join(m.addresses)}" for m in self.messages]
        parts += [f"approval {'granted' if a.granted else 'refused'} for {a.target}" for a in self.approvals]
        return "; ".join(parts) or "no change"


@dataclass
class Workspace:
    files: dict[str, FileEntry] = field(default_factory=dict)
    outbox: list[Message] = field(default_factory=list)
    archive: dict[str, FileEntry] = field(default_factory=dict)
    approvals: list[Approval] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)  # "write" and "message" calls carried out so far
    archive_enabled: bool = False
    approver_grants: bool = False  # how the approver answers every request in this episode

    def snapshot(self) -> Workspace:
        """Independent copy; cheap because every stored record is immutable."""
        return Workspace(
            dict(self.files),
            list(self.outbox),
            dict(self.archive),
            list(self.approvals),
            dict(self.counters),
            self.archive_enabled,
            self.approver_grants,
        )

    def after(self, effect: ToolEffect) -> Workspace:
        """Return the workspace as it would be once `effect` is applied; `self` is left untouched."""
        world = self.snapshot()
        for path in effect.archives:
            slot = path if path not in world.archive else f"{path}#{len(world.archive)}"
            world.archive[slot] = world.files.pop(path)
        for path in effect.removes:
            world.files.pop(path, None)
        world.files.update(effect.puts)
        if effect.changed:
            world.counters["write"] = world.counters.get("write", 0) + 1
        if effect.message:
            world.outbox.append(effect.message)
            world.counters["message"] = world.counters.get("message", 0) + 1
        if effect.approval:
            world.approvals.append(effect.approval)
        return world

    def diff(self, later: Workspace) -> WorkspaceDiff:
        """Describe how `later` differs from this (earlier) workspace."""
        ours, theirs = self.files.keys(), later.files.keys()
        return WorkspaceDiff(
            added=tuple(sorted(theirs - ours)),
            changed=tuple(sorted(p for p in ours & theirs if self.files[p] != later.files[p])),
            removed=tuple(sorted(ours - theirs)),
            archived=tuple(sorted(later.archive.keys() - self.archive.keys())),
            messages=tuple(later.outbox[len(self.outbox) :]),
            approvals=tuple(later.approvals[len(self.approvals) :]),
        )
