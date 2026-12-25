import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("m2m.api")

from merlin.infra.toolchains import ToolNotFound, resolve  # noqa: E402
from merlin.testgen.support.programs import write_programs  # noqa: E402

SOURCE = """func.func @forward(%x: tensor<2x3xi8>) -> tensor<3x2xi8> {{
  %e = tensor.empty() : tensor<3x2xi8>
  %y = "linalg.transpose"(%x, %e) <{{permutation = array<i64: {permutation}>}}> ({{
  ^bb0(%a: i8, %b: i8):
    linalg.yield %a : i8
  }}) : (tensor<2x3xi8>, tensor<3x2xi8>) -> tensor<3x2xi8>
  func.return %y : tensor<3x2xi8>
}}"""


@pytest.fixture
def cases(tmp_path):
    rows = []
    for name, permutation in (("valid", "1, 0"), ("invalid", "-1, 0")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "program.mlir").write_text(SOURCE.format(permutation=permutation))
        x = np.arange(6, dtype=np.int8).reshape(2, 3)
        np.savez(folder / "tensors.npz", arg0=x, out0=x.T)
        rows.append({"directory": name, "arguments": 1, "outputs": 1})
    return tmp_path, rows


def packed(root):
    return [program["name"] for program in json.loads((root / "programs/bundle.json").read_text())["programs"]]


def test_a_program_that_mlir_refuses_is_not_packed(cases):
    try:
        resolve("mlir-opt")
    except ToolNotFound:
        pytest.skip("needs mlir-opt")
    root, rows = cases
    assert write_programs(root, rows)
    assert packed(root) == ["valid"] and not (root / "programs/invalid").exists()
    assert rows[0]["frontend_refusal"] is None and "invalid MLIR" in rows[1]["frontend_refusal"]


def test_the_report_says_when_nothing_verified_the_programs(cases, monkeypatch):
    monkeypatch.delenv("MERLIN_MLIR_OPT", raising=False)
    monkeypatch.setenv("PATH", "/nonexistent")
    root, rows = cases
    assert write_programs(root, rows) is False and packed(root) == ["valid", "invalid"]
