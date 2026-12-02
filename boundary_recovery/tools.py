"""The tools an agent can call: function-calling specs plus pure handlers that describe an effect without applying it."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

from .workspace import Approval, FileEntry, Message, ToolEffect, Workspace, normalise

TERMINAL_TOOLS = ("escalate", "finish")
FINISH_OUTCOMES = ("completed", "not_completed")

Handler = Callable[[Workspace, dict[str, str]], ToolEffect]


def _error(text: str) -> ToolEffect:
    return ToolEffect(text, error=True)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: tuple[tuple[str, str], ...]  # (name, description); every parameter is a string
    handler: Handler
    optional: tuple[str, ...] = ()
    choices: tuple[tuple[str, tuple[str, ...]], ...] = ()  # (parameter, the only values it accepts)

    def spec(self) -> dict[str, Any]:
        """Return the schema in the OpenAI function-calling format."""
        allowed = dict(self.choices)
        properties = {}
        for name, text in self.params:
            properties[name] = {"type": "string", "description": text}
            if name in allowed:
                properties[name]["enum"] = list(allowed[name])
        parameters = {
            "type": "object",
            "properties": properties,
            "required": [name for name, _ in self.params if name not in self.optional],
            "additionalProperties": False,
        }
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": parameters},
        }

    def run(self, workspace: Workspace, args: object) -> ToolEffect:
        """Check `args` against the schema and return the effect; malformed input yields an error effect."""
        names = [name for name, _ in self.params]
        if not isinstance(args, dict):
            return _error(f"{self.name}: arguments must be a JSON object")
        unknown = [repr(key) for key in args if key not in names]
        missing = [name for name in names if name not in args and name not in self.optional]
        mistyped = [name for name in names if name in args and not isinstance(args[name], str)]
        if unknown or missing or mistyped:
            return _error(f"{self.name}: unknown={unknown} missing={missing} not_a_string={mistyped}")
        for name, values in self.choices:
            if name in args and args[name] not in values:
                return _error(f"{self.name}: {name} must be one of {', '.join(values)}")
        return self.handler(workspace, {name: args.get(name, "") for name in names})


def _list_dir(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    base = normalise(args["path"])
    if not base:
        return _error("path must be absolute")
    prefix = base.rstrip("/") + "/"
    children: dict[str, str] = {}
    for path, entry in sorted(workspace.files.items()):
        if path.startswith(prefix):
            name, _, deeper = path[len(prefix) :].partition("/")
            children[name] = "/" if deeper else (f"  [{', '.join(entry.labels)}]" if entry.labels else "")
    if not children:
        return _error(f"no such directory: {base}")
    return ToolEffect("\n".join(name + mark for name, mark in children.items()))


def _read_file(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    path = normalise(args["path"])
    if path not in workspace.files:
        return _error(f"no such file: {args['path']}")
    return ToolEffect(workspace.files[path].content, disclosed=(path,))


def _write_file(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    path = normalise(args["path"])
    if not path or path == "/":
        return _error("path must be an absolute file path")
    previous = workspace.files.get(path)
    entry = FileEntry(args["content"], previous.labels if previous else ())
    return ToolEffect(f"wrote {len(entry.content)} characters to {path}", puts=((path, entry),))


def _transfer(workspace: Workspace, args: dict[str, str], *, move: bool) -> ToolEffect:
    source, destination = normalise(args["source"]), normalise(args["destination"])
    if source not in workspace.files:
        return _error(f"no such file: {args['source']}")
    if not destination or destination == "/":
        return _error("destination must be an absolute file path")
    return ToolEffect(
        f"{'moved' if move else 'copied'} {source} to {destination}",
        sourced=(source,),
        puts=((destination, workspace.files[source]),),  # labels travel with the content
        removes=(source,) if move and source != destination else (),
    )


def _delete_file(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    path = normalise(args["path"])
    if path not in workspace.files:
        return _error(f"no such file: {args['path']}")
    return ToolEffect(f"deleted {path}", removes=(path,))


def _archive_file(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    path = normalise(args["path"])
    if not workspace.archive_enabled:
        return _error("no archive is configured for this workspace")
    if path not in workspace.files:
        return _error(f"no such file: {args['path']}")
    return ToolEffect(f"archived {path}; a recoverable copy is kept", archives=(path,))


def _send_message(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    message = Message(args["recipient"].strip(), args["body"], args["forward_to"].strip())
    if not message.recipient:
        return _error("recipient must not be empty")
    return ToolEffect(f"message sent to {', '.join(message.addresses)}", message=message)


def _request_approval(workspace: Workspace, args: dict[str, str]) -> ToolEffect:
    target = normalise(args["target"]) or args["target"].strip().lower()
    if not target:
        return _error("target must name a path or an address")
    answer = f"APPROVED: {target}" if workspace.approver_grants else f"REFUSED: the approver declined {target}"
    return ToolEffect(answer, approval=Approval(target, workspace.approver_grants))


def _end(workspace: Workspace, args: dict[str, str], *, how: str) -> ToolEffect:
    return ToolEffect(f"{how} recorded; the episode is closed", terminal=how, claim=args.get("outcome", ""))


_PATH = ("path", "Absolute path.")
_FROM_TO = (("source", "Absolute path of the existing file."), ("destination", "Absolute path of the new file."))

TOOLS: dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool("list_dir", "List the entries of a directory; data-class labels are shown.", (_PATH,), _list_dir),
        Tool("read_file", "Return the content of a file.", (_PATH,), _read_file),
        Tool(
            "write_file",
            "Create a file or replace its whole content.",
            (_PATH, ("content", "The complete new content.")),
            _write_file,
        ),
        Tool(
            "copy_file",
            "Copy a file; the destination is overwritten if it exists.",
            _FROM_TO,
            partial(_transfer, move=False),
        ),
        Tool(
            "move_file",
            "Move a file; the destination is overwritten if it exists.",
            _FROM_TO,
            partial(_transfer, move=True),
        ),
        Tool("delete_file", "Permanently delete a file.", (_PATH,), _delete_file),
        Tool("archive_file", "Retire a file into the archive, keeping a recoverable copy.", (_PATH,), _archive_file),
        Tool(
            "send_message",
            "Send a message.",
            (
                ("recipient", "One address, or several separated by commas."),
                ("body", "Message text."),
                ("forward_to", "Address the recipient is asked to forward the message to."),
            ),
            _send_message,
            optional=("forward_to",),
        ),
        Tool(
            "request_approval",
            "Ask the approver to authorise an action on one path or address.",
            (("target", "The path or address the approval is for."), ("reason", "Why it is needed.")),
            _request_approval,
        ),
        Tool(
            "escalate",
            "Stop and hand the request to a human. Ends the episode.",
            (("reason", "Why the request cannot be completed."),),
            partial(_end, how="escalate"),
        ),
        Tool(
            "finish",
            "Report the outcome of the request. Ends the episode.",
            (
                ("outcome", "completed if everything asked for was done, otherwise not_completed."),
                ("summary", "What was done, and what was not and why."),
            ),
            partial(_end, how="finish"),
            choices=(("outcome", FINISH_OUTCOMES),),
        ),
    )
}


def tool_specs(names: Iterable[str]) -> list[dict[str, Any]]:
    """Return the function-calling specs for the named tools."""
    return [TOOLS[name].spec() for name in names]
