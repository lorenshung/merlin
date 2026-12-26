"""``merlin oot offload``: the judgement from one Spike run, the harness, the CLI and the experiment wiring."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from oot_fixtures import make_compiler

from tests.assertions import raises

from merlin.agent.codex.settings import ConfigError
from merlin.agent.config import load_config
from merlin.oot import cli
from merlin.oot.grading import offload
from merlin.oot.grading.families import FAMILIES
from merlin.oot.grading.probe import Program, draw
from merlin.oot.grading.run import Param, inputs_for, signature
from merlin.oot.repository.manifest import load
from merlin.verification import reference

EXPERIMENT = Path(__file__).resolve().parents[3] / "examples" / "designs" / "gemmini" / "experiments" / "compiler"


def _judge(stdout: str, code: int | None = 0, fraction: float = offload.HOST_FRACTION) -> offload.Result:
    return offload.judge(offload.Result("p", "matmul", {"m": 2, "k": 2, "n": 2}), stdout, code, fraction)


def test_no_accelerator_command_fails():
    result = _judge("merlin-oot-offload commands=0 right=4 total=4\n")
    assert not result.passed and "issued no accelerator command" in result.detail


def test_outputs_right_without_the_accelerator_fail():
    result = _judge("merlin-oot-offload commands=12 right=3 total=4\n")
    assert not result.passed and "host core computed them" in result.detail
    assert (result.commands, result.right, result.total) == (12, 3, 4)


def test_a_program_without_an_output_that_needs_a_product_fails():
    assert not _judge("merlin-oot-offload commands=12 right=0 total=0\n").passed


def test_outputs_that_need_the_accelerator_pass():
    result = _judge("merlin-oot-offload commands=12 right=1 total=4\n")
    assert result.passed and result.right == 1


@pytest.mark.parametrize(("produced", "passed"), [([0, 5, 0, 7], True), ([0, 5, 0, 3], False)])
def test_only_outputs_that_need_a_product_count(tmp_path, produced, passed):
    def array(name, values):
        return f"int {name}[] = {{{', '.join(map(str, values))}}};\n"

    (tmp_path / "count.c").write_text(
        "#include <stdio.h>\n" + array("out", produced) + array("out_expected", [0, 5, 0, 3])
        + array("out_idle", [0, 5, 4, 0]) + "int main(void) { long right = 0, total = 0;\n"
        + offload.COUNT.format(size=4, name="out")
        + f'printf("{offload.MARKER} commands=12 right=%ld total=%ld\\n", right, total); }}')
    subprocess.run(["cc", str(tmp_path / "count.c"), "-o", str(tmp_path / "count")], check=True)
    result = _judge(subprocess.run([tmp_path / "count"], capture_output=True, text=True, check=True).stdout)
    assert (result.passed, result.total) == (passed, 1)


def _idle(family: str, shape: dict) -> tuple[list, list]:
    program = Program(family, FAMILIES[family].program(shape), shape, family)
    params = signature(program.text)
    inputs = inputs_for(params, 5, 0)
    return inputs, offload.idle_outputs(program, inputs, reference.evaluate(reference.parse(program.text), inputs))


def test_a_shortcut_and_a_bias_reach_the_output_when_every_product_is_zero():
    inputs, (idle,) = _idle("block", {"cin": 4, "cm": 1, "f": 4, "h": 2, "w": 2, "stride": 1, "shortcut": "identity"})
    np.testing.assert_array_equal(idle, np.maximum(inputs[0] + inputs[-1].reshape(1, 4, 1, 1), 0))
    assert idle.any()


def test_a_pool_has_no_weights_so_all_its_nonzero_outputs_count():
    _, (idle,) = _idle("pool", {"pool": "avg", "c": 3, "h": 2, "w": 2})
    assert not idle.any()


def _graded(monkeypatch, tmp_path, families: str, count: int, seed: int) -> tuple[list[dict], list[dict]]:
    """The programs ``offload`` grades and the ones ``draw`` gives for the same seed."""
    repo = tmp_path / "repo"
    if not repo.exists():
        make_compiler(repo)
        (tmp_path / "spike").touch()
    monkeypatch.setattr(offload, "_link", lambda *_, **__: "not linked")
    tools = SimpleNamespace(bin=tmp_path, compile_env=dict)
    kinds = tuple(families.split(","))
    report = offload.offload(repo, count=count, seed=seed, families=kinds, out=tmp_path / "out", tools=tools)
    manifest = load(repo)
    drawn = draw(count, seed, kinds=kinds, max_dim=16, unit=manifest.target, manifest=manifest)
    return report.programs, [p.describe() for p in drawn]


@pytest.mark.parametrize(("family", "seed"), [("conv", 88), ("residual", 114), ("block", 240)])
def test_a_program_without_an_output_that_needs_a_product_is_redrawn(monkeypatch, tmp_path, family, seed):
    graded, drawn = _graded(monkeypatch, tmp_path, family, 2, seed)
    assert graded[0]["sha256"] != drawn[0]["sha256"] and graded[1] == drawn[1]
    assert [p["family"] for p in graded] == [family, family]
    assert _graded(monkeypatch, tmp_path, family, 2, seed)[0] == graded


def test_programs_with_outputs_that_need_a_product_stay_as_drawn(monkeypatch, tmp_path):
    graded, drawn = _graded(monkeypatch, tmp_path, "matmul,matmul_bias,matmul_chain,dispatch_batched", 8, 9001)
    assert graded == drawn


def test_the_threshold_is_configurable():
    assert not _judge("merlin-oot-offload commands=5 right=1 total=4\n", fraction=0.25).passed


def test_a_program_spinning_on_commands_depends_on_the_accelerator():
    assert _judge("", offload.SPIN_EXIT).passed


def test_a_program_that_traps_fails():
    assert not _judge("", 3).passed


def test_the_harness_counts_skipped_commands_and_right_outputs():
    params = [Param("lhs", "i8", (2, 3)), Param("rhs", "i8", (3, 2)), Param("out", "i32", (2, 2), output=True)]
    inputs = [np.ones((2, 3), np.int8), np.ones((3, 2), np.int8)]
    source = offload.harness("p", params, inputs, [np.full((2, 2), 3, np.int32)],
                             [np.zeros((2, 2), np.int32)])
    assert "++merlin_commands" in source and "out_expected" in source and "0x5a5a5a5a" in source
    assert f"tohost_exit({offload.SPIN_EXIT})" in source


def test_the_cli_registers_offload(capsys):
    with pytest.raises(SystemExit):
        cli.main(["offload", "--help"])
    assert "--max-host-fraction" in capsys.readouterr().out


def test_every_arm_of_the_compiler_experiment_is_gated_on_offload():
    from merlin.agent.config import read_settings

    for name in ("run.json", "run-fpga.json"):
        tiers = {t["name"]: t for t in read_settings(EXPERIMENT / name)["grader"]["tiers"]}
        gate, final = tiers["offload"], tiers["offload-final"]
        assert not gate.get("advisory") and not gate.get("final") and "--min-level" not in gate["argv"]
        assert final["final"] and "matmul_bias" in final["argv"][final["argv"].index("--families") + 1]


def test_the_oot_input_is_a_config_choice(tmp_path):
    config = load_config(EXPERIMENT / "run.json")
    assert config.oot.input == "merlin.placed"
    assert config.oot.accepts == ("dispatch", "dispatch_bias", "dispatch_batched")
    raw = json.loads((EXPERIMENT / "run.json").read_text())
    raw["oot"]["input"] = "merlin.prepared"
    del raw["oot"]["accepts"]
    raw["task"]["paths"]["DESIGN"] = str((EXPERIMENT / "../../spec").resolve())
    for key in ("prompt_file", "instructions_file"):
        raw["task"][key] = str(EXPERIMENT / raw["task"][key])
    raw["task"]["tool_inputs"] = {}
    for tier in raw["grader"]["tiers"]:
        tier["cwd"] = str((EXPERIMENT / tier["cwd"]).resolve())
    (tmp_path / "run.json").write_text(json.dumps(raw))
    assert load_config(tmp_path / "run.json").oot.input == "merlin.prepared"
    raw["oot"]["input"] = "linalg"
    (tmp_path / "run.json").write_text(json.dumps(raw))
    with raises(ConfigError, contains="oot.input"):
        load_config(tmp_path / "run.json")


def test_doctor_requires_the_bundle_a_qualify_tier_grades(monkeypatch, tmp_path):
    from merlin.agent import doctor
    from merlin.agent.config import load_config

    tiers = {t.name: t for t in load_config(EXPERIMENT / "run.json").tiers}
    assert doctor._qualify_bundle(tiers["format"]) is None
    assert doctor._qualify_bundle(tiers["public-phase"]) is None  # it names its bundle
    monkeypatch.setenv("MERLIN_QUALIFY_BUNDLE", str(tmp_path))
    assert doctor._qualify_bundle(tiers["model"]).status == "fail"
    (tmp_path / "bundle.json").write_text("{}")
    assert doctor._qualify_bundle(tiers["whole-phase"]).status == "ok"
