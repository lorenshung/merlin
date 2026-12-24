from dataclasses import replace
from types import SimpleNamespace

import pytest

from merlin.compiler.frontend import ir
from merlin.contracts import load_design, write_design
from merlin.oot import designs
from merlin.oot.grading import host_work
from merlin.oot.grading import phase as grading
from merlin.oot.grading.host_work import HostWork, Limits, conversions, count, layout, limits, problem

ENTRY, RETURN, STACK = 0x80002000, 0x80003000, 0x80100000
INPUT, OUTPUT, TABLE = 0x80004000, 0x80006000, 0x80005000


def log(*steps):
    """Spike's records for a call at ENTRY. A step is (instruction, effects)."""
    lines = [
        "core   0: 0x0000000080001000 (0x00000013) auipc ra, 0x1",
        f"core   0: 3 0x0000000080001000 (0x00000013) x1 {RETURN:#018x}",
        "core   0: 0x0000000080001004 (0x00000013) c.addi sp, -16",
        f"core   0: 3 0x0000000080001004 (0x00000013) x2 {STACK:#018x}",
    ]
    for index, (instruction, effects) in enumerate(steps):
        pc = f"{ENTRY + 4 * index:#018x} (0x00000013)"
        lines += [f"core   0: {pc} {instruction}", f"core   0: 3 {pc} {effects}"]
    return [*lines, f"core   0: {RETURN:#018x} (0x00000013) c.nop"]


def work(*steps):
    return count(log(*steps), ENTRY, [(INPUT, TABLE + 0x100)], [(INPUT, INPUT + 0x100)])


def load(register, address, op="lw"):
    return f"{op}      {register}, 0(a0)", f"x15 0x0000000000000001 mem {address:#018x}"


def store(register, address, op="sw"):
    return f"{op}      {register}, 0(a1)", f"mem {address:#018x} 0x00000001"


def test_arithmetic_on_an_input_held_in_read_only_memory_counts():
    assert work(load("a5", INPUT), ("addw    a5, a5, a4", "x15 0x2"), store("a5", OUTPUT)) == HostWork(1, 0, 8)


def test_floating_point_is_counted_apart():
    steps = load("fa5", INPUT, "flw"), ("fmul.s  fa5, fa5, fa4", "f15 0x2"), store("fa5", OUTPUT, "fsw")
    assert work(*steps) == HostWork(1, 1, 8)


def test_addresses_counters_and_command_operands_are_free():
    assert work(
        ("addi    a0, a0, 64", "x10 0x1"), ("c.slli  a0, 3", "x10 0x1"), load("a5", TABLE),
        ("c.or    a5, a0", "x15 0x1"), ("custom3 a5, a0", ""),
    ) == HostWork()


def test_data_stays_data_through_a_compressed_operation_and_the_stack():
    slot = STACK - 8
    assert work(
        ("c.addi  sp, -16", f"x2 {STACK - 16:#018x}"), load("a5", INPUT), store("a5", slot),
        ("c.li    a5, 0", "x15 0x0"), ("c.addw  a5, a4", "x15 0x0"), load("a5", slot),
        ("c.addw  a5, a4", "x15 0x0"),
    ) == HostWork(1, 0, 4)


def test_values_the_accelerator_wrote_are_data():
    assert work(load("a5", OUTPUT), ("mulw    a5, a5, a4", "x15 0x2")).arithmetic == 1


def test_the_global_pointer_does_not_make_writable_memory_constant():
    symbols = """0000000080002000 T forward
0000000080003000 R merlin_arg0
0000000080003040 R merlin_arg1_expected
0000000080004000 b merlin_arg1
0000000080004800 R __global_pointer$
0000000080006000 B _end
"""
    sections = """  [ 3] .text             PROGBITS        0000000080002000 003000 000800 00  AX  0   0  2
  [ 6] .rodata           PROGBITS        0000000080003000 004340 000080 00   A  0   0 64
  [ 8] .bss              NOBITS          0000000080004000 005808 002000 00  WA  0   0 64
  [11] .comment          PROGBITS        0000000000000000 005880 00001b 01  MS  0   0  1
"""
    assert layout(symbols, sections) == (
        ENTRY, [(0x80002000, 0x80002800), (0x80003000, 0x80003080)],
        [(0x80003000, 0x80003040), (0x80004000, 0x80004800)],
    )


def test_an_uncountable_program_is_refused():
    with pytest.raises(ValueError, match="vector instruction vle8.v"):
        work(("vle8.v  v0, (a0)", "x1 0x1"))
    with pytest.raises(ValueError, match="did not return"):
        count(log(load("a5", INPUT))[:-1], ENTRY, [], [])


@pytest.mark.parametrize("measured,message", [
    (HostWork(16, 4, 32), None),
    (HostWork(17, 0, 0), "1.06 host arithmetic"),
    (HostWork(5, 5, 0), "0.31 host floating-point"),
    (HostWork(0, 0, 33), "0.52 bytes of data"),
])
def test_each_limit_applies_per_output_element(measured, message):
    found = problem(measured, Limits(), elements=16, element_bytes=4)
    assert found is None if message is None else message in found


def test_a_design_replaces_only_the_limits_it_states(tmp_path):
    atlas = load_design(designs.root() / "atlas/spec")
    assert limits(atlas) == Limits(1.0, 0.25, 0.5)
    stated = {"float_per_element": 0, "data_bytes_per_output_byte": 1.5}
    one, both = (replace(atlas, software={**atlas.software, "host_work_limits": chosen})
                 for chosen in ({"arithmetic_per_element": 2}, stated))
    assert limits(one) == Limits(2, 0.25, 0.5)
    assert limits(load_design(write_design(both, tmp_path / "spec"))) == Limits(1.0, 0, 1.5)


@pytest.mark.parametrize("measured,passes", [(HostWork(6, 0, 8), True), (HostWork(7, 0, 8), False)])
def test_grading_fails_a_correct_program_above_a_limit(measured, passes, monkeypatch, tmp_path):
    module = ir.parse("""func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
      func.return %x : tensor<2x3xf32>
    }""")
    outcome = SimpleNamespace(passed=True, detail="exact", elf=str(tmp_path / "forward.elf"))
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: measured)
    grading._limit_host_work(outcome, SimpleNamespace(module=module), Limits(), None, None, 1, None)
    assert outcome.passed is passes
    assert ("the host does the work" in outcome.detail) is not passes


SCALE = "%r = arith.mulf %x, %k : f32"
QUANTIZE = """%s = arith.mulf %x, %k : f32
        %n = math.roundeven %s : f32
        %b = arith.maximumf %n, %low : f32
        %c = arith.minimumf %b, %high : f32
        %r = arith.fptosi %c : f32 to i8"""
DEQUANTIZE = """%f = arith.sitofp %x : i8 to f32
        %r = arith.divf %f, %k : f32"""
SQUARE = """%s = arith.mulf %x, %x : f32
        %r = arith.fptosi %s : f32 to i8"""
EXPONENTIAL = """%s = math.exp %x : f32
        %r = arith.fptosi %s : f32 to i8"""


def program(*steps):
    """A 2x3 program whose steps are (body, source element, result element), each reading the one before."""
    lines, kinds = [], [steps[0][1], *(result for _, _, result in steps)]
    for n, (body, source, result) in enumerate(steps):
        lines.append(f"""%e{n} = tensor.empty() : tensor<2x3x{result}>
      %{n + 1} = linalg.generic {{indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]}}
        ins(%{n} : tensor<2x3x{source}>) outs(%e{n} : tensor<2x3x{result}>) {{
      ^bb0(%x: {source}, %o: {result}):
        {body}
        linalg.yield %r : {result}
      }} -> tensor<2x3x{result}>""")
    body = "\n      ".join(lines)
    text = f"""#id = affine_map<(d0, d1) -> (d0, d1)>
    func.func @forward(%0: tensor<2x3x{kinds[0]}>) -> tensor<2x3x{kinds[-1]}> {{
      %k = arith.constant 64.0 : f32
      %low = arith.constant -128.0 : f32
      %high = arith.constant 127.0 : f32
      {body}
      func.return %{len(steps)} : tensor<2x3x{kinds[-1]}>
    }}"""
    return ir.entry_function(ir.parse(text))


@pytest.mark.parametrize("steps,work", [
    ([(QUANTIZE, "f32", "i8")], HostWork(36, 36, 30)),
    ([(DEQUANTIZE, "i8", "f32")], HostWork(12, 12, 30)),
    ([(SCALE, "f32", "f32"), (QUANTIZE, "f32", "i8")], HostWork(42, 42, 30)),
])
def test_converting_a_float_input_or_output_is_allowed(steps, work):
    assert conversions(program(*steps)) == work


def test_arithmetic_between_the_conversions_is_not_allowed():
    ends = (QUANTIZE, "f32", "i8"), (DEQUANTIZE, "i8", "f32")
    middle = (DEQUANTIZE, "i8", "f32"), (QUANTIZE, "f32", "i8")
    assert conversions(program(ends[0], *middle, ends[1])) == conversions(program(*ends)) == HostWork(48, 48, 60)


@pytest.mark.parametrize("steps", [
    [(SCALE, "f32", "f32")],
    [(SQUARE, "f32", "i8")],
    [(EXPONENTIAL, "f32", "i8")],
    [(DEQUANTIZE, "i8", "f32"), (QUANTIZE, "f32", "i8")],
])
def test_other_work_is_not_a_conversion(steps):
    assert conversions(program(*steps)) == HostWork()


@pytest.mark.parametrize("extra,passes", [(0, True), (2, False)])
def test_grading_allows_only_the_conversions(extra, passes, monkeypatch, tmp_path):
    function = program((QUANTIZE, "f32", "i8"), (DEQUANTIZE, "i8", "f32"))
    allowed = conversions(function)
    measured = HostWork(allowed.arithmetic + extra, allowed.floating + extra, allowed.data_bytes)
    outcome = SimpleNamespace(passed=True, detail="exact", elf=str(tmp_path / "forward.elf"))
    monkeypatch.setattr(host_work, "measure", lambda *_, **__: measured)
    grading._limit_host_work(outcome, SimpleNamespace(module=function.parent_op()), Limits(), None, None, 1, None)
    assert outcome.passed is passes
