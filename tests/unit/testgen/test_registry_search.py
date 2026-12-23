"""Torch names here are examples of what the search must find by itself."""

import pytest

torch = pytest.importorskip("torch")

from merlin.testgen.support.registry import (  # noqa: E402
    Call, Program, Slot, candidate_calls, join_traced, matrix_calls, probe_shapes, screen,
)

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
