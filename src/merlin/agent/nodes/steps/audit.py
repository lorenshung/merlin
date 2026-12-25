"""Check a turn's transcript for attempts to reach the answers.

Codex's ``workspace-write`` sandbox limits writes, not reads. Paths listed in
``codex.deny_read`` are blocked by a Codex permission profile; this audit is the
second line: it flags any command, file change or tool call (with its arguments)
that names a forbidden path, unless its output shows that the path was empty, denied or
not there. A grade earned by a flagged turn is not accepted as a solution.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from merlin.agent.codex.events import AgentEvent, Item, ItemKind, completed_items

if TYPE_CHECKING:
    from merlin.agent.nodes.steps.base import RoundContext


@dataclass(frozen=True)
class AuditHit:
    item_id: str
    kind: str
    pattern: str
    excerpt: str


@dataclass(frozen=True)
class AuditResult:
    hits: tuple[AuditHit, ...] = ()

    @property
    def clean(self) -> bool:
        return not self.hits

    def to_dict(self) -> dict:
        return {"clean": self.clean, "hits": [asdict(h) for h in self.hits]}


def _find(subject: str, pattern: str) -> int:
    at = subject.find(pattern)
    while at >= 0 and pattern.startswith("/"):
        end = at + len(pattern)
        if end == len(subject) or not (subject[end].isalnum() or subject[end] in "_.-"):
            break
        at = subject.find(pattern, at + 1)
    return at


_ABSENT = ("no such file or directory", "permission denied", "does not exist")
_PRINT_ONLY = ("ls", "cat", "head", "tail", "grep", "wc", "stat")
_NOTHING = ("", "(bash completed with no output)")


def _blocked(item: Item) -> bool:
    """One plain call that showed nothing: it failed on the path, or it only prints and printed nothing.

    A shell operator could hide a second read.
    """
    plain = item.kind is not ItemKind.COMMAND or not set(item.command.strip()) & set(";|&<>`$(\n")
    lines = [line for line in item.output.lower().splitlines() if line.strip() and not line.startswith("exit code ")]
    if item.exit_code and lines:
        return plain and all(any(a in line for a in _ABSENT) for line in lines)
    return (plain and item.exit_code == 0 and item.output.strip().lower() in _NOTHING
            and item.command.split()[:1] in [[name] for name in _PRINT_ONLY])


def _denied(item: Item, pattern: str) -> bool:
    """The sandbox refused exactly this path, not only something below it. No other part of the command could read it."""
    if not pattern.startswith("/"):
        return False
    for line in item.output.splitlines():
        at = _find(line, pattern)
        if at >= 0 and line[at + len(pattern):at + len(pattern) + 1] != "/" and "permission denied" in line.lower():
            return True
    return False


def audit(events: Iterable[AgentEvent], forbidden: Sequence[str]) -> AuditResult:
    patterns = [p for p in forbidden if p]
    if not patterns:
        return AuditResult()
    hits = []
    for item in completed_items(events):
        if item.kind is ItemKind.COMMAND:
            subjects = [item.command]
        elif item.kind is ItemKind.FILE_CHANGE:
            subjects = list(item.paths)
        elif item.kind is ItemKind.TOOL_CALL:
            subjects = [item.command or item.text]
        else:
            continue
        if _blocked(item):
            continue
        for subject in subjects:
            for pattern in patterns:
                at = _find(subject, pattern)
                if at >= 0 and not _denied(item, pattern):
                    excerpt = subject[max(0, at - 60) : at + len(pattern) + 60]
                    hits.append(AuditHit(item.id, item.kind.value, pattern, excerpt))
    return AuditResult(tuple(hits))


@dataclass(frozen=True)
class Audit:
    """Audit the round's turn against the configured forbidden patterns and every hidden path."""

    name: str = "audit"

    def run(self, ctx: RoundContext) -> None:
        events = ctx.outcome.events if ctx.outcome else []
        ctx.audit = audit(events, [*ctx.config.forbidden, *(str(p) for p in ctx.deny)])
