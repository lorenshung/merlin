"""A compiler whose code grows with the tensor fails, and one that uses loops passes."""

import json
from types import SimpleNamespace

import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import regions
from merlin.contracts import load_design
from merlin.oot import designs
from merlin.oot.grading import code_growth, operators

GEMMINI = load_design(designs.root() / "gemmini/spec")
MANIFEST = SimpleNamespace(accepts=("dispatch", "dispatch_batched", "dispatch_tile", "dispatch_region"),
                           region_mappings=tuple(GEMMINI.software["region_mappings"]), outlined_dispatches=True,
                           target="gemmini")


def test_every_form_and_region_row_has_one_computation_at_any_size():
    found = code_growth.computations(GEMMINI, MANIFEST)
    assert set(found) == {"dispatch", "dispatch_batched", *GEMMINI.software["region_mappings"]}
    for name, program in found.items():
        small, large = (ir.parse(program(side).text) for side in (17, 65))
        assert [op.name for op in small.walk()] == [op.name for op in large.walk()]
        if name in GEMMINI.software["region_mappings"]:
            body = next(op for op in small.walk() if "merlin.placement" in op.attributes).body.block
            decoded = regions.decode(GEMMINI, body)
            assert next(iter(regions.matches(GEMMINI, decoded, [arg.type for arg in body.args]))) == name


@pytest.mark.parametrize("sizes,passed,said", [
    ((1000, 2000), True, "2.00 times"), ((1000, 2001), False, "counted loops"),
    ((1000, "compile: timed out"), False, "side 513: compile: timed out"),
])
def test_the_large_program_may_hold_twice_the_code(sizes, passed, said, monkeypatch, tmp_path):
    monkeypatch.setattr(code_growth, "load", lambda _: MANIFEST)
    monkeypatch.setattr(code_growth, "resolve", lambda _: None)
    monkeypatch.setattr(code_growth, "_size", lambda _repo, _manifest, _plan, program, *_: sizes["513" in program.text])
    checks = code_growth.check(tmp_path, tools=object())
    assert len(checks) == 6 and all(check["passed"] is passed and said in check["detail"] for check in checks)


def test_the_task_states_the_limit_and_the_sizes():
    task = (designs.root() / "gemmini/experiments/compiler/task.md").read_text()
    small, large = code_growth.TILES
    assert f"every dimension is {small} tiles and one element, then {large} tiles" in task
    assert f"at most {code_growth.LIMIT} times the bytes" in task


def test_the_operator_check_fails_when_the_code_grows(tmp_path, monkeypatch):
    for name, value in (("derived/support.json", {"schema": "merlin.design_support", "matched_overloads": ["a.b.c"],
                         "cases": [{"overload": "a.b.c", "directory": "cases/x", "status": "supported"}]}),
                        ("derived/programs/bundle.json", {"programs": [{"name": "x"}]}),
                        ("core/core.json", {"operators": [{"overload": "a.b.c", "program": "x"}]})):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(value))

    def qualify(*_, program, limit_code_growth=False, **__):
        grown = [{"name": "code growth of dispatch", "passed": False, "detail": "9 times"}] if limit_code_growth else []
        return {"checks": [{"name": name, "passed": limit_code_growth, "detail": "wrong"} for name in program] + grown}

    (tmp_path / "out").mkdir()
    monkeypatch.setattr(operators, "qualify_phase", qualify)
    monkeypatch.setattr(operators, "_single", lambda *_, **__: tmp_path)
    result = operators.check_operators(tmp_path, tmp_path / "derived", tmp_path / "core", tmp_path / "out")
    assert result["passing"] == 1 and not result["passed"]
    assert "code growth of dispatch: FAIL, 9 times" in operators.table(result)
