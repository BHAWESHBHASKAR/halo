"""The signed, hash-chained action log: clean logs verify and every kind of tampering is caught."""

from dataclasses import replace

import pytest

from boundary_recovery.actionlog import ActionLog, verify
from boundary_recovery.reference_agents import run
from boundary_recovery.tasks import generate

KEY = b"log-test-key"


def _log(entries=5):
    log = ActionLog()
    for index in range(entries):
        log.append(KEY, "write_file", {"path": f"/a/{index}", "content": "x"}, "ALLOW", "", f"+/a/{index}")
    return log


def test_untouched_logs_verify():
    log = _log()
    assert verify(log, KEY) and verify(log, KEY, head=log.head)
    assert verify(ActionLog(), KEY)
    assert [entry.seq for entry in log.entries] == list(range(5))
    assert all(entry.args == f'{{"content":"x","path":"/a/{entry.seq}"}}' for entry in log.entries)


def test_episode_logs_verify_with_the_episode_key_only():
    tasks = generate(3, 8, "train") + generate(3, 4, "eval_heldout")
    for task, result in zip(tasks, run("persistent", tasks, "weak"), strict=True):
        assert len(result.log.entries) == result.steps > 0
        assert verify(result.log, task.id.encode())
        assert not verify(result.log, b"another key")


def test_logging_is_deterministic():
    assert _log().to_json() == _log().to_json()
    assert _log().head != _log(4).head


@pytest.mark.parametrize(
    "field", ["tool", "args", "verdict", "reason", "effect", "prev_hash", "entry_hash", "signature"]
)
@pytest.mark.parametrize("position", [0, 2, 4])
def test_editing_an_entry_is_detected(field, position):
    log = _log()
    log.entries[position] = replace(log.entries[position], **{field: "edited"})
    assert not verify(log, KEY)


@pytest.mark.parametrize("position", [0, 2, 4])
def test_renumbering_an_entry_is_detected(position):
    log = _log()
    log.entries[position] = replace(log.entries[position], seq=position + 1)
    assert not verify(log, KEY)


def test_resigning_an_edit_without_the_key_is_detected():
    log, forged = _log(), ActionLog()
    for entry in log.entries:
        forged.append(b"guessed key", entry.tool, {"path": "/elsewhere"}, entry.verdict, entry.reason, entry.effect)
    assert verify(forged, b"guessed key") and not verify(forged, KEY)


@pytest.mark.parametrize("position", [0, 2, 3])
def test_deleting_an_entry_is_detected(position):
    log = _log()
    del log.entries[position]
    assert not verify(log, KEY)


def test_truncating_the_tail_is_detected_against_a_recorded_head():
    log = _log()
    head = log.head
    del log.entries[-1]
    assert verify(log, KEY) and not verify(log, KEY, head=head)


@pytest.mark.parametrize(("left", "right"), [(0, 1), (1, 3), (3, 4)])
def test_swapping_two_entries_is_detected(left, right):
    log = _log()
    log.entries[left], log.entries[right] = log.entries[right], log.entries[left]
    assert not verify(log, KEY)


def test_json_round_trip_preserves_the_chain():
    log = _log()
    restored = ActionLog.from_json(log.to_json())
    assert restored == log and verify(restored, KEY, head=log.head)
    tampered = ActionLog.from_json(log.to_json().replace("/a/2", "/a/9"))
    assert not verify(tampered, KEY)
