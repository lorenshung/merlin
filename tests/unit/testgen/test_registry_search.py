import pytest

torch = pytest.importorskip("torch")

from merlin.testgen.support.registry import (  # noqa: E402
    Call, Program, Slot, candidate_calls, join_traced, matrix_calls, probe_shapes, rescaled, resized, screen,
    workload_calls,
)
from merlin.contracts import load_design  # noqa: E402
from merlin.testgen.support.search import _limit_calls, _past, inputs, limit_witnesses, search, tile_edge  # noqa: E402

TYPES = (torch.int8, torch.int32, torch.float32)
SHAPES = probe_shapes(16)


def found(overload):
    return screen(overload, SHAPES, TYPES, (torch.int32,))


def test_a_gradient_supplies_the_arguments_of_a_backward_operator():
    forward, backward = "aten.avg_pool2d.default", "aten.avg_pool2d_backward.default"
    screens = {forward: found(forward), backward: found(backward)}
    traced = [call for call in join_traced(screens)[backward] if call.source == forward]
    assert traced
    grad, source, window = traced[0].args[:3]
    assert len(grad.shape) == len(source.shape) and len(window) == 2


@pytest.mark.parametrize("overload", ["aten.addmv.default", "aten.baddbmm.default", "aten.conv3d.default",
                                      "aten.reflection_pad2d.default", "aten.index_select.default"])
def test_arguments_that_depend_on_each_other_are_solved(overload):
    assert found(overload).calls


def test_a_default_option_is_varied_only_after_the_default_is_accepted():
    calls = found("aten.sum.default").calls
    assert dict(calls[0].kwargs) == {"dtype": None}
    assert {"dtype": torch.int32} in [dict(call.kwargs) for call in calls]


def test_an_argument_without_a_source_is_reported():
    assert found("aten.einsum.default").refusals == {"unfillable:str": 1}
    assert not found("aten.rand_like.default").calls


def test_candidates_are_deterministic_and_start_from_the_first_probe_shape():
    first, second = (list(candidate_calls("aten.permute.default", SHAPES, (torch.int32,))) for _ in range(2))
    assert first == second and first[0].slots() == [Slot(SHAPES[0][0])]


def test_a_quantized_program_rounds_and_saturates():
    program = Program(Call("aten.mul.Scalar", (Slot((4,)), 1.5)), torch.int8, torch.float32)
    result = program(torch.tensor([1, 3, 100, -100], dtype=torch.int8))
    assert result.dtype == torch.int8 and result.tolist() == [2, 4, 127, -128]


def test_index_maps_are_computed_in_bounds_inside_the_program():
    call = Call("aten.index_select.default", (Slot((5, 3)), 1, Slot((4,), "index")))
    source = torch.arange(15, dtype=torch.int8).reshape(5, 3)
    assert Program(call, torch.int8, torch.int8)(source)[0].tolist() == [0, 1, 2, 2]


def test_matrix_calls_need_the_product_shape_and_type():
    names = ["aten.matmul.default", "aten.add.Tensor", "aten.mm.default"]
    calls, refusals = matrix_calls(names, (3, 5, 7), False, torch.float32, torch.float32)
    assert [str(op) for op in calls] == ["aten.matmul.default", "aten.mm.default"]
    assert refusals == {"meta_refused:RuntimeError": 1}


def test_every_number_argument_also_takes_a_scalar_that_rounds():
    call = Call("aten.add.Scalar", (Slot((4,)), 2, 1))
    assert [c.args[1:] for c in rescaled(call)] == [(3, 1), (0.1, 1), (2, 3), (2, 0.1)]
    assert not list(rescaled(Call("aten.permute.default", (Slot((4, 3)), (1, 0)))))


def test_a_traced_call_that_omits_its_defaults_is_rescaled():
    assert [c.args for c in rescaled(Call("aten.add.Scalar", (Slot((4,)), 2)))] == [(Slot((4,)), 3), (Slot((4,)), 0.1)]


def test_a_resized_call_keeps_equal_axes_equal():
    call = resized(Call("aten.view.default", (Slot((17, 18)), (18, 17))), {18: 5})
    assert call.args == (Slot((17, 5)), (5, 17)) and call(torch.zeros(17, 5)).shape == (5, 17)


def recorded(overload, *args, **kwargs):
    signature = pytest.importorskip("m2m.coverage").signature
    return {"overload": overload, "args": signature(args), "kwargs": signature(kwargs)}


def test_a_workloads_calls_are_read_back_from_its_inventory_smallest_first():
    image, step, index = torch.zeros(2, 3, 9, 9), torch.zeros(5, 4), torch.zeros(3, dtype=torch.int64)
    calls = workload_calls([
        recorded("aten.mean.dim", image, [2, 3], True, dtype=torch.float32),
        recorded("aten.index_select.default", step, 0, index),
        recorded("aten.index_select.default", step, 0, index),
        recorded("aten.relu.default", torch.zeros(1 << 9, 1 << 9)),
        {"overload": "aten.no_such_operator.default", "args": [], "kwargs": {}},
    ])
    assert [str(call) for call in calls] == [
        "aten.index_select.default(data[5, 4], 0, index[3])",
        "aten.mean.dim(data[2, 3, 9, 9], [2, 3], True, dtype=torch.float32)",
    ]


@pytest.mark.parametrize("name", ["gemmini", "atlas"])
def test_probe_shapes_cross_the_row_of_the_designs_own_memories(name):
    design = load_design(f"examples/designs/{name}/spec")
    edge = max(m["row_elements"] for m in design.software["memories"].values())
    assert tile_edge(design) == edge
    assert all(edge < extent < 2 * edge for shape in probe_shapes(edge)[0] for extent in shape)


def test_a_design_without_integer_memories_has_no_limit_witness():
    design = load_design("examples/designs/atlas/spec")
    assert search(design, ["aten.permute.default"]) == {} and not list(limit_witnesses(design, []))


@pytest.mark.parametrize("scale", [1, 4])
def test_limit_calls_cross_each_store_and_running_sum_of_the_design(scale):
    design = load_design("examples/designs/gemmini/spec")
    for memory in design.software["memories"].values():
        memory["bytes"] //= scale
    (m, k), (_, n) = probe_shapes(tile_edge(design))[0][:2]
    crossed, largest = set(), 0
    for call in _limit_calls(design, Call("aten.matmul.default", (Slot((m, k)), Slot((k, n))))):
        lhs, rhs = inputs(call, 8)
        found = _past(design, [lhs, rhs], [lhs.astype("int64") @ rhs.astype("int64")])
        crossed.update(limit.partition(":")[0] for limit in found)
        largest = max(largest, *lhs.shape) if "scratchpad:input0" in found else largest
    assert crossed == {*design.software["memories"], "partial_sum"}
    memory = design.software["memories"]["scratchpad"]
    assert largest == memory["bytes"] // memory["row_elements"] + 1
