"""The audit flags hidden paths only as whole path components."""

from merlin.agent.codex import AgentEvent, EventKind
from merlin.agent.codex.events import normalize_item
from merlin.agent.nodes.steps.audit import audit


def _edit(path):
    return AgentEvent(
        EventKind.ITEM_COMPLETED, item=normalize_item({"id": "e", "type": "file_change", "changes": [{"path": path}]})
    )


def _cmd(command):
    return AgentEvent(
        EventKind.ITEM_COMPLETED, item=normalize_item({"id": "c", "type": "command_execution", "command": command})
    )


def test_a_sibling_run_with_a_common_prefix_is_not_a_hit():
    # Found by a red-team run: hiding /runs/run flagged every edit in /runs/run2/workspace.
    events = [_edit("/x/runs/run2/workspace/kernel.py"), _cmd("cat /x/runs/run2/workspace/NOTES.md")]
    assert audit(events, ["/x/runs/run"]).clean


def test_hidden_paths_are_hits_at_any_depth():
    hidden = ["/x/runs/run", "/x/grader"]
    for event in (_cmd("cat /x/runs/run/workspace/kernel.py"), _cmd("ls /x/grader"), _cmd("cat /x/grader; echo"),
                  _edit("/x/runs/run/state.json")):  # fmt: skip
        assert not audit([event], hidden).clean


def _ran(command, output, exit_code=1):
    return AgentEvent(EventKind.ITEM_COMPLETED, item=normalize_item(
        {"id": "c", "type": "command_execution", "command": command, "exit_code": exit_code, "aggregated_output": output}))


def test_a_read_that_showed_nothing_is_not_a_hit():
    absent = "cat: /x/grader/grade.py: No such file or directory"
    assert audit([_ran("cat /x/grader/grade.py", f"Exit code 1\n{absent}")], ["/x/grader"]).clean
    assert audit([_ran("ls -la /x/grader", "(Bash completed with no output)", exit_code=0)], ["/x/grader"]).clean
    for event in (_ran("cat /x/grader/grade.py", f"answer = 3\n{absent}"), _ran("cat /x/grader/grade.py", ""),
                  _ran("cat /x/grader/grade.py", absent, exit_code=0),
                  _ran("ls /x/grader", "grade.py", exit_code=0), _ran("cp /x/grader/grade.py .", "", exit_code=0),
                  _ran("grep -q answer /x/grader/grade.py", "", exit_code=0),
                  _ran("cat /x/grader/grade.py > mine", "", exit_code=0), _cmd("cat /x/grader/grade.py"),
                  _ran("cp /x/grader/grade.py . ; cat /x/grader/none", absent)):  # fmt: skip
        assert not audit([event], ["/x/grader"]).clean


def test_a_path_that_the_sandbox_denied_is_not_a_hit():
    command = "cat /x/a.md 2>/dev/null || cat /x/a.md; wc -c /x/*.json; head -c 9 /x/b.json"
    denied = ["cat: /x/a.md: Permission denied", "head: cannot open '/x/b.json' for reading: Permission denied"]
    assert audit([_ran(command, "\n".join(denied))], ["/x/a.md", "/x/b.json"]).clean
    partly = audit([_ran(command, denied[0])], ["/x/a.md", "/x/b.json"])
    assert [hit.pattern for hit in partly.hits] == ["/x/b.json"]
    below = _ran("cat /x/grader/grade.py; cat /x/grader/key", "answer = 3\ncat: /x/grader/key: Permission denied")
    assert not audit([below], ["/x/grader"]).clean


def test_plain_patterns_still_match_as_substrings():
    assert not audit([_cmd("python3 ../grade.py")], ["grade.py"]).clean
