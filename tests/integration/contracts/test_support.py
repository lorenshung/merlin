"""Search ATen without using the application's case roster."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.assertions import raises

from merlin.contracts import load_design
from merlin.testgen.support import generate_support, satisfies


MATCHED = {
    "aten._int_mm.default": "matmul", "aten.matmul.default": "matmul", "aten.baddbmm.default": "matmul",
    "aten.conv2d.default": "matmul",
    "aten.conv2d.padding": "matmul", "aten.convolution.default": "matmul", "aten.linalg_multi_dot.default": "matmul",
    "aten.permute.default": "transfer", "aten.full.default": "transfer", "aten.embedding.default": "transfer",
    "aten.sum.default": "accumulate", "aten.mean.dim": "accumulate", "aten.add.Tensor": "accumulate",
    "aten.mul.Scalar": "weighted", "aten.div.Scalar": "accumulate",
}
REFUSED = {
    "aten.exp.default": ("unmatched", "region_refused"),
    "aten.dot.default": ("unmatched", "region_refused:product_of_inputs"),
    "aten.any.default": ("unmatched", "result_type:bool"),
    "aten.rand_like.default": ("untried", "unsupported_tag:nondeterministic_seeded"),
    "aten.einsum.default": ("untried", "unfillable:str"),
    "aten.empty_like.default": ("unmatched", None),
}


@pytest.fixture(scope="module")
def design():
    pytest.importorskip("m2m.api")
    pytest.importorskip("torch")
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    # The capability search uses no names from the application case roster.
    design.application["matmuls"].clear()
    design.application.pop("reference_kernels", None)
    return design


@pytest.fixture(scope="module")
def searched(design, tmp_path_factory):
    out = tmp_path_factory.mktemp("support") / "discovery"
    return out, generate_support(design, out, overloads=[*MATCHED, *REFUSED], jobs=4)


def test_the_admitted_cases_form_one_bundle_with_the_same_outputs(searched):
    from merlin.api import load_bundle, prepare

    out, report = searched
    cases = {row["directory"].rpartition("/")[2].replace("-", "_"): row for row in report["cases"]}
    programs = {program.name: program for program in prepare(load_bundle(out / "programs"))}
    assert programs.keys() == {name for name, row in cases.items() if row["frontend_refusal"] is None}
    assert any(row["source"] == "region" for name, row in cases.items() if name in programs)
    for name in programs:
        with (np.load(out / cases[name]["directory"] / "tensors.npz") as case,
              np.load(out / "programs" / name / "outputs.npz") as packed):
            for index, key in enumerate(packed.files):
                np.testing.assert_array_equal(packed[key], case[f"out{index}"], strict=True)


def test_every_overload_has_a_mapping_or_a_reason(searched):
    _, report = searched
    overloads = report["overloads"]
    assert report["registry_overloads"] > len(report["functional_schemas"]) > len(overloads)
    assert overloads.keys() == {*MATCHED, *REFUSED}
    assert report["matched_overloads"] == sorted(MATCHED)
    for name, mapping in MATCHED.items():
        assert mapping in {match["mapping"] for match in overloads[name]["matches"]}, overloads[name]
    for name, (status, reason) in REFUSED.items():
        assert overloads[name]["status"] == status and overloads[name]["reason"].startswith(reason or ""), overloads[name]


def test_the_kept_calls_round_and_overfill_each_store_and_running_sum(design, searched):
    out, report = searched
    rows = [row for row in report["cases"] if row["source"] in ("region", "operator_family")]
    factors = [scale for row in rows if row["overload"] == "aten.mul.Scalar" for scale in row["region"].get("scales", ())]
    assert any(math.frexp(factor)[0] != 0.5 for factor in factors)
    inputs, sums = [], []
    for row in rows:
        with np.load(out / row["directory"] / "tensors.npz") as tensors:
            inputs += [tensors[f"arg{i}"] for i in range(row["arguments"])]
            sums += [tensors[f"out{i}"] for i in range(row["outputs"]) if tensors[f"out{i}"].dtype == np.int32]

    def overfills(store, values):
        memory = design.memory(store)
        lines = [math.prod(v.shape[:-1]) * math.ceil(v.shape[-1] / memory["row_elements"]) for v in values if v.ndim]
        return max(lines) * memory["row_bytes"] > memory["bytes"]

    assert overfills("scratchpad", inputs) and overfills("accumulator", sums)
    (partial_sum,) = {rule["partial_sum"] for rule in design.numerics["reductions"].values()}
    limit = 1 << (design.numerics["formats"][partial_sum]["bits"] - 1)
    assert any(np.abs(value.astype(np.int64)).max() >= limit for value in sums)


def test_the_kept_calls_include_int64_float_and_empty_values(searched):
    out, report = searched
    seen = set()
    for row in report["cases"]:
        if row["source"] not in ("region", "operator_family"):
            continue
        with np.load(out / row["directory"] / "tensors.npz") as tensors:
            arrays = [tensors[f"arg{i}"] for i in range(row["arguments"])]
            seen |= {(row["overload"], row["form"], str(tensors[f"out{i}"].dtype)) for i in range(row["outputs"])}
            seen |= {(row["overload"], "empty") for a in arrays if not a.size}
    assert ("aten.sum.default", "raw", "int64") in seen and ("aten.sum.default", "empty") in seen
    assert {("aten.div.Scalar", form, "float32") for form in ("returned", "boundary")} <= seen


def test_each_kind_of_sum_reads_the_saturated_result_of_each_mapping_that_rescales(searched):
    out, report = searched
    chains = [row for row in report["cases"] if row["source"] == "chain"]
    kinds = {(row["mapping"], row["exit"]) for row in chains}
    assert {("matmul", "raw"), ("accumulate", "raw"), ("accumulate", "scaled")} <= kinds and not report["refused_chains"]
    products = {(row["mapping"], row["exit"]) for row in chains if row["call"].startswith("aten._int_mm.default")}
    assert products == kinds and len({row["call"].partition(" -> ")[0].partition("(")[0] for row in chains}) > 1
    packed = {program["name"] for program in json.loads((out / "programs/bundle.json").read_text())["programs"]}
    assert {row["directory"].rpartition("/")[2].replace("-", "_") for row in chains} <= packed


def test_no_program_of_a_mapped_call_is_marked_for_the_host(searched):
    out, report = searched
    marked = {row["directory"] for row in report["cases"] if "host_only" in row}
    assert marked and all(f"[{directory}]" in (out / "README.md").read_text() for directory in marked)
    assert {row["source"] for row in report["cases"] if row.get("directory") in marked} == {"refused"}
    programs = json.loads((out / "programs/bundle.json").read_text())["programs"]
    packed = {row["directory"].rpartition("/")[2].replace("-", "_") for row in report["cases"] if row.get("frontend_refusal", "") is None}
    assert {program["name"] for program in programs if "host_only" in program} == packed & {
        directory.rpartition("/")[2].replace("-", "_") for directory in marked}


def test_every_derived_obligation_is_satisfied(design, searched):
    out, report = searched
    assert [m["mapping"] for m in report["mappings"]] == ["matmul", "transfer", "accumulate", "weighted", "weighted_wide"]
    for mapping in report["mappings"]:
        assert mapping["obligations"] and all(o["status"] == "satisfied" for o in mapping["obligations"])
        assert {o["expect_match"] for o in mapping["obligations"]} == (
            {True} if mapping["mapping"] == "weighted_wide" else {True, False})
    matmul = report["mappings"][0]
    tails = {o["geometry"]: report["cases"][o["case"]]["shape_mkn"]
             for o in matmul["obligations"] if o["form"] == "raw"}
    assert tails["m_tail"] == (17, 16, 16)
    assert tails["k_tail"] == (16, 18, 16)
    assert tails["n_tail"] == (16, 16, 19)
    assert set(matmul["unbound_readouts"]) == {"rectified", "requant_half_up", "shift_rne", "wrapped"}
    (floor,) = [o for o in matmul["obligations"] if o["form"] == "floor"]
    case = report["cases"][floor["case"]]
    space = json.loads((out / case["directory"] / "placement.json").read_text())
    assert any("math.floor" in op["body_ops"] and op["placement"] == "host_under_current_rules"
               for op in space["operations"])
    assert not floor["expect_match"] and satisfies(case, floor)
    assert not satisfies(dict(case, regions=[]), floor)
    assert json.loads((out / "support.json").read_text())["design_sha256"] == design.sha256
    with pytest.raises(FileExistsError):
        generate_support(design, out)


def test_kept_calls_lower_or_decode_to_their_mapping(design, searched):
    out, report = searched
    kept = [case for case in report["cases"] if case["source"] in ("operator_family", "region")]
    assert kept and all(case["status"] == "checked" for case in kept)
    for case in kept:
        assert (out / case["directory"] / "program.pt2").is_file()
        if case["source"] == "operator_family":
            assert case["interface_exact"] and case["interface"]["dispatches"] == {design.name: 1}
        elif case["form"] == "raw":
            assert case["mapping"] in case["region"]["admitted"]


def test_a_mapping_without_readouts_has_no_generator(design, tmp_path):
    without_readouts = deepcopy(design)
    without_readouts.software.pop("readout_bindings")
    without_readouts.software.pop("region_mappings")
    (gap,) = generate_support(without_readouts, tmp_path / "gap", overloads=[])["mappings"]
    assert gap["status"] == "no_generator_for_mapping" and not gap["obligations"]


def test_published_aten_source_and_cache_are_bound_to_the_same_export(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.api")
    from merlin.common.digest import write_pretty_json
    from merlin.oot.repository.aten_witnesses import publish_aten
    from merlin.testgen.workload.aten_source import load_declaration, write_declaration
    from merlin.testgen.workload.index import index_cases
    from merlin.testgen.workload.pytorch_corpus import package_cases

    class Matmul(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.aten._int_mm.default(lhs, rhs)

    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    source = tmp_path / "source"
    source.mkdir()
    model = Matmul()
    inputs = (torch.ones((2, 16), dtype=torch.int8), torch.ones((16, 8), dtype=torch.int8))
    golden = model(*inputs)
    export = torch.export.export(model, inputs)
    torch.export.save(export, source / "program.pt2")
    write_declaration(export, source / "program.py")

    destination = tmp_path / "numerical/registry"
    package_cases(design, destination, [("matmul", source, inputs, [golden.numpy()])])
    pair = (destination / "bundle/bundle.json", destination / "lowered/lowering.json")
    (row,) = index_cases(tmp_path, [pair])
    repository = tmp_path / "oot/gemmini"
    publish_aten(tmp_path, repository, design.name, [row])
    directory = repository / "tests/aten"
    (case,) = json.loads((directory / "index.json").read_text())["cases"]
    declaration = (directory / case["pytorch_source"]).resolve()
    interface = (directory / case["interface"]).resolve()
    assert declaration.is_relative_to(directory)
    assert interface == tmp_path / row["interface"]
    assert torch.equal(load_declaration(declaration)(*inputs)[0], golden)

    receipt = tmp_path / row["lowering"]
    record = json.loads(receipt.read_text())
    record["source"]["program.pt2"] = "0" * 64
    write_pretty_json(receipt, record)
    with raises(ValueError, contains="was not verified against its captured PyTorch case"):
        list(index_cases(tmp_path, [pair]))
