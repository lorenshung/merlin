import random
from math import prod

import numpy as np
import pytest
from xdsl.dialects.builtin import IntegerType, TensorType, f32

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body
from merlin.compiler.interface.regions import Access, RegionRefused, check, decode, draw, emit, matches
from merlin.contracts import load_design
from merlin.contracts.numerics import readout
from merlin.verification import reference

GEMMINI = load_design("examples/designs/gemmini/spec")
FORMATS = {name: IntegerType(int(name[1:])) for name in ("i8", "i32")} | {"f32": f32}
TERMS = ("row", "operand", "column", "weight")


def tensors(*texts):
    """``"2x3xi8"`` as a tensor type."""
    return [TensorType(FORMATS[element], [int(d) for d in shape]) for *shape, element in (t.split("x") for t in texts)]


def table(shape, taps, accesses, types):
    """The terms of a region from its definition, one loop iteration at a time."""
    found = {}
    for point in np.ndindex(*shape, *taps):
        for access in accesses:
            extents = types[access.operand].get_shape()
            at = [sum(m * p for m, p in zip(row, point)) + o for row, o in zip(access.matrix, access.offset)]
            if all(0 <= a < extent for a, extent in zip(at, extents)):
                key = (int(np.ravel_multi_index(point[:len(shape)], shape)) if shape else 0, access.operand,
                       int(np.ravel_multi_index(at, extents)))
                found[key] = found.get(key, 0) + access.weight
    return sorted((*key, weight) for key, weight in found.items() if weight)


def terms(region):
    return list(zip(*(getattr(region.linear, name).tolist() for name in TERMS)))


def value(region, inputs):
    """What a decoded region computes, from the design's scalar readout."""
    linear, total = region.linear, region.linear.constant.tolist()
    for row, operand, column, weight in terms(region):
        total[row] += weight * inputs[operand].ravel()[column].item()
    if region.exit == "copy" or not GEMMINI.numerics["readouts"][region.exit]["steps"]:
        return total
    narrow = [readout.evaluate(GEMMINI, region.exit, (t + 2**31) % 2**32 - 2**31, scale=float(s))
              for t, s in zip(total, region.scale)]
    return [max(v, 0) for v in narrow] if region.relu else narrow


def draws(types, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(-128, 128, t.get_shape()).astype(reference.storage_dtype(str(t.element_type))) for t in types]


def evaluated(block, inputs):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Region

    function = func.FuncOp("forward", (block.arg_types, block.last_op.operand_types), Region(block))
    return reference.evaluate(builtin.ModuleOp([function]), inputs)


WINDOW = (3, 3), (3, 3), [Access(0, ((2, 0, 1, 0), (0, 2, 0, 1)), (-1, -1))], ["6x6xi8"]
CASES = {
    "window": (*WINDOW, {"exit": "raw"}, "accumulate"),
    "prefix_sum": ((5, 4), (5,), [Access(0, ((1, 0, -1), (0, 1, 0)), (0, 0))], ["5x4xi8"], {"exit": "raw"}, "accumulate"),
    "flip_and_pad": ((7, 4), (), [Access(0, ((-1, 0), (0, 1)), (5, 0))], ["5x4xi8"], {"constant": 9}, "transfer"),
    "transpose_and_broadcast": ((2, 4, 5), (), [Access(0, ((0, 0, 1), (0, 1, 0)), (0, 0))], ["5x4xf32"], {}, "transfer"),
    "concat": ((7, 4), (), [Access(0, ((1, 0), (0, 1)), (0, 0)), Access(1, ((1, 0), (0, 1)), (-5, 0))],
               ["5x4xi8", "2x4xi8"], {}, "transfer"),
    "weighted_sum": ((5, 4), (), [Access(0, ((1, 0), (0, 1)), (0, 0), 3), Access(1, ((0, 0), (0, 1)), (0, 0), -2)],
                     ["5x4xi8", "1x4xi8"], {"constant": 7, "exit": "raw"}, "weighted"),
    "scaled_window": (*WINDOW, {"exit": "scaled", "scale": 0.0725, "relu": True}, "accumulate"),
    "scale_per_output": (*WINDOW, {"exit": "scaled", "scale": np.linspace(0.01, 0.5, 9)}, "accumulate"),
    "fill": ((2, 3), (), [], [], {"constant": -4}, "transfer"),
}


@pytest.mark.parametrize("name", CASES)
def test_an_emitted_body_decodes_to_its_definition(name):
    shape, taps, accesses, texts, options, mapping = CASES[name]
    types = tensors(*texts)
    block = emit(GEMMINI, shape, taps, accesses, types, **options)
    _check_tensor_body(block)
    region, = decode(GEMMINI, block)
    assert terms(region) == table(shape, taps, accesses, types)
    assert region.linear.rows == prod(shape) and region.exit == options.get("exit", "copy")
    assert region.relu == options.get("relu", False)
    if "scale" in options:
        assert np.array_equal(region.scale, np.broadcast_to(np.float32(options["scale"]), prod(shape)))
    assert matches(GEMMINI, [region], types)[0] == mapping
    inputs = draws(types)
    assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()


def test_a_row_refuses_what_it_does_not_declare():
    types = tensors("5x4xi8", "1x4xi8")
    regions = decode(GEMMINI, emit(GEMMINI, *CASES["weighted_sum"][:3], types, exit="raw"))
    for mapping, code in {"transfer": "undeclared_exit", "accumulate": "weight_range", "absent": "undeclared_mapping"}.items():
        with pytest.raises(RegionRefused) as refusal:
            check(GEMMINI, mapping, regions, types)
        assert refusal.value.code == code


def body(text):
    return ir.entry_function(ir.parse(text)).body.block


REDUCE = """func.func @forward(%x: {0}<4x3xi8>) -> tensor<3xi8> {{
  %init = arith.constant dense<0> : tensor<3xi8>
  %y = linalg.reduce ins(%x : {0}<4x3xi8>) outs(%init : tensor<3xi8>) dimensions = [0]
    (%a: i8, %b: i8) {{
      %s = arith.addi %a, %b : i8
      linalg.yield %s : i8
    }}
  func.return %y : tensor<3xi8>
}}"""


def test_a_tensor_reduction_is_a_pure_body():
    _check_tensor_body(body(REDUCE.format("tensor")))
    with pytest.raises(InterfaceError, match="linalg.reduce is not a pure"):
        _check_tensor_body(body(REDUCE.format("memref")))


EXITS = [("transfer", "copy"), *((name, exit) for name in ("accumulate", "weighted") for exit in ("raw", "scaled"))]


@pytest.mark.parametrize("mapping,exit", EXITS)
def test_draws_are_legal_bodies_of_the_requested_row(mapping, exit):
    for seed in range(12):
        size = (16, 15, 33)[seed % 3]
        block, record = draw(GEMMINI, mapping, exit, random.Random(seed), size)
        again, _ = draw(GEMMINI, mapping, exit, random.Random(seed), size)
        assert again.is_structurally_equivalent(block)
        assert size in record.values() and all(type(v) is int and v > 0 for v in record.values())
        types = list(block.arg_types)
        _check_tensor_body(block)
        region, = decode(GEMMINI, block)
        assert region.exit == exit and region.linear.row.size and matches(GEMMINI, [region], types)[0] == mapping
        inputs = draws(types, seed)
        assert value(region, inputs) == evaluated(block, inputs)[0].ravel().tolist()
