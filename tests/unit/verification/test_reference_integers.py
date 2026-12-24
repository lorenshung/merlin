import numpy as np
import pytest

from merlin.verification import reference

LHS, RHS = np.array([-1, 1, 0, -128], np.int8), np.array([1, -1, 0, 127], np.int8)
PROGRAM = """
func.func @forward(%a : {source}, %b : {source}) -> {result} {{
  %r = {op}
  return %r : {result}
}}
"""


def run(op, source, result, lhs, rhs):
    module = reference.parse(PROGRAM.format(op=op, source=source, result=result))
    return [reference.evaluate(module, [a, b])[0].item() for a, b in zip(lhs, rhs, strict=True)]


@pytest.mark.parametrize("predicate,expected", [
    ("ult", [False, True, False, False]), ("ule", [False, True, True, False]),
    ("ugt", [True, False, False, True]), ("uge", [True, False, True, True]),
    ("slt", [True, False, False, True]),
])
def test_a_comparison_reads_its_operands_with_the_sign_its_predicate_names(predicate, expected):
    assert run(f"arith.cmpi {predicate}, %a, %b : i8", "i8", "i1", LHS, RHS) == expected


def test_a_true_bit_sign_extends_to_minus_one():
    bits = np.array([True, False, True, False])
    assert run("arith.extsi %a : i1 to i32", "i1", "i32", bits, bits) == [-1, 0, -1, 0]


def test_truncation_to_a_bit_keeps_the_lowest_one():
    values = np.array([2, 3, -1, -2], np.int8)
    assert run("arith.trunci %a : i8 to i1", "i8", "i1", values, values) == [False, True, True, False]
