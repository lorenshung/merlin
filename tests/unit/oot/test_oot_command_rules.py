import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from merlin.infra.spike_commands import read
from merlin.oot import designs
from merlin.oot.engines import NotMeasured
from merlin.oot.grading import command_rules, phase, rtlchecks

RULES = command_rules.declared("gemmini", designs.root() / "gemmini")
RECORDED = Path(__file__).parent / "data/rtlchecks/matmul_0_40x17x23.json"
ENTRY, RETURN, STACK = 0x80002000, 0x80003000, 0x80100000


def issued():
    return json.loads(RECORDED.read_text())["events"]


def problem(events):
    return command_rules.problem(events, RULES)


def test_the_design_gives_the_bounds_that_the_rtl_has():
    facts, protocol = RULES
    assert (facts.scratchpad_rows, facts.accumulator_rows, facts.dim) == (16384, 1024, 16)
    assert (facts.input_bytes, facts.accumulator_bytes) == (1, 4)
    named = {protocol.classes.get(name, name) for name in facts.functs.values()}
    assert {*protocol.transfers, *protocol.stores, *protocol.loads, protocol.config_class} <= named


def test_a_design_without_a_command_protocol_has_no_rules(tmp_path):
    assert command_rules.declared("atlas", designs.root() / "atlas") is None


def test_a_correct_program_passes_and_each_fault_is_named():
    assert problem(issued()) is None
    assert "no fence follows the last command" in problem([e for e in issued() if e["op"] != "fence"])

    def without(cls):
        commands = rtlchecks.decode(rtlchecks.Trace("", events=issued()), *RULES)
        dropped = {command.event for command in commands if command.cls == cls}
        return problem([event for i, event in enumerate(issued()) if i not in dropped])

    assert "CONFIG_EX" in without("CONFIG_EX") and "PRELOAD" in without("PRELOAD")
    events = issued()
    store = next(e for e in events if e.get("insn", 0) >> 25 == 3)
    store["rs2"] |= 1 << 12  # a row bit that the accumulator does not have
    assert "row bits beyond its depth" in problem(events)


CONFIG, MVIN, MVOUT, COMPUTE, PRELOAD = 0, 2, 3, 4, 6
OVERWRITE, ADD = 1 << 31, 3 << 30


def move(funct, local, *, rows=16, cols=16):
    insn = 0x7B | 3 << 12 | funct << 25
    return {"op": "rocc", "pc": 0, "insn": insn, "rs1": 0x80400000, "rs2": rows << 48 | cols << 32 | local}


def loaded(*events):
    """The recorded program with ``events`` before its last fence."""
    recorded = issued()
    last = max(i for i, event in enumerate(recorded) if event["op"] == "fence")
    return problem([*recorded[:last], {"op": "fence", "pc": 0}, *events, *recorded[last:]])


def test_two_loads_into_the_same_rows_need_a_fence_unless_both_accumulate():
    first, fence = move(MVIN, OVERWRITE | 32), {"op": "fence", "pc": 0}
    unordered = "earlier load may still be writing"
    assert unordered in loaded(first, move(MVIN, ADD | 32))
    assert unordered in loaded(move(MVIN, ADD | 32), first)
    assert unordered in loaded(first, move(MVIN, ADD | 40))
    assert unordered in loaded(move(MVIN, 32), move(MVIN, 32))
    assert loaded(first, fence, move(MVIN, ADD | 32)) is None
    assert loaded(move(MVIN, ADD | 32), move(MVIN, ADD | 32)) is None
    assert loaded(first, move(MVIN, ADD | 48)) is None
    assert loaded(first, move(MVIN, 32)) is None


def test_a_store_of_the_rows_orders_the_loads_around_it():
    first, fence = move(MVIN, OVERWRITE | 32), {"op": "fence", "pc": 0}
    store = move(MVOUT, OVERWRITE | 32) | {"rs1": 0x80500000}
    assert loaded(first, store, move(MVIN, OVERWRITE | 32), fence) is None
    part = move(MVOUT, OVERWRITE | 32, rows=4) | {"rs1": 0x80500000}
    assert loaded(first, part, move(MVIN, OVERWRITE | 32), fence) is None
    assert "earlier load may still be writing" in loaded(first, part, move(MVIN, OVERWRITE | 40), fence)


def product(local):
    return [move(PRELOAD, local), move(COMPUTE, 0) | {"rs1": 16 << 48 | 16 << 32}]


def test_a_load_and_a_product_do_not_add_into_two_banks_at_once():
    mixed, fence = "the banks share one adder", {"op": "fence", "pc": 0}
    bank = RULES[0].accumulator_rows // RULES[0].accumulator_banks
    load, other = move(MVIN, ADD), product(ADD | bank)
    assert mixed in loaded(load, *other) and mixed in loaded(*other, load)
    assert mixed in loaded(move(MVIN, ADD | bank - 8), *product(ADD | bank - 32))
    assert loaded(load, fence, *other) is None and loaded(*other, fence, load) is None
    assert loaded(load, *product(ADD | 32)) is None and loaded(*product(ADD | 32), load) is None
    assert loaded(move(MVIN, OVERWRITE), *other) is None and loaded(load, *product(OVERWRITE | bank)) is None
    assert loaded(load, *product(OVERWRITE), *other) is None
    assert loaded(*other, move(MVIN, OVERWRITE | bank), load) is None
    four_blocks = move(CONFIG, 0) | {"rs1": 16 << 16 | 1, "rs2": 64}, move(MVIN, ADD | bank - 32, cols=64)
    assert mixed in loaded(*four_blocks, *product(ADD | bank - 112))
    assert loaded(*four_blocks[:1], move(MVIN, ADD | bank - 32, cols=32), *product(ADD | bank - 112)) is None


@pytest.mark.parametrize("activation,scale,safe", [(1, 0xBF800000, False), (1, 0x3F800000, True), (0, 0xBF800000, True)])
def test_a_store_does_not_rectify_with_a_negative_scale(activation, scale, safe):
    said = loaded(move(CONFIG, 0) | {"rs1": activation << 2 | 2, "rs2": scale << 32 | 16})
    assert said is None if safe else "rectifies before it scales" in said


def test_a_failure_shows_no_value_that_the_program_stored():
    events = [e for e in issued() if e["op"] != "fence"]
    store = next(e for e in events if e.get("insn", 0) >> 25 == 3)
    events.append({"op": "load", "pc": 0x80002222, "addr": store["rs1"], "size": 4})
    assert "0x80002222" in problem(events) and f"{store['rs1']:x}" not in problem(events)


def log(*steps):
    lines = [f"core   0: 3 0x0000000080001000 (0x00000013) x1 {RETURN:#018x}"]
    for index, (word, text, effects) in enumerate(steps):
        pc = f"{ENTRY + 4 * index:#018x} ({word:#010x})"
        lines += [f"core   0: {pc} {text}", f"core   0: 3 {pc} {effects}"]
    return [*lines, f"core   0: {RETURN:#018x} (0x00000013) c.nop"]


COMMAND = 0x7B | 3 << 12 | 10 << 15 | 11 << 20
FENCE = 0x0FF0000F, "fence   iorw,iorw", ""


def test_the_log_gives_the_commands_and_the_host_accesses_before_a_fence():
    load = 0x13, "lw      a5, 0(a0)", "x15 0x1 mem 0x0000000080004000"
    store = 0x13, "c.sdsp  a5, 8(sp)", f"mem {STACK:#018x} 0x0000000000000001"
    steps = [load, (0x13, "c.li    a0, 5", "x10 0x5"), (COMMAND, "custom3 a0, a1", ""), load, store, load, FENCE, store]
    events = read(log(*steps), ENTRY, 0x7B)
    assert [event["op"] for event in events] == ["rocc", "store", "load", "fence"]
    assert (events[0]["rs1"], events[1]["addr"], events[1]["size"], events[2]["size"]) == (5, STACK, 8, 4)
    assert read(log(*steps)[:-1], ENTRY, 0x7B) is None


@pytest.mark.parametrize("found,passed,said", [
    (None, True, "exact"), ("no fence follows the last command", False, "unsafe on the hardware: no fence"),
    (NotMeasured("spike", 1), None, "its commands were not measured"),
])
def test_grading_fails_an_exact_program_that_breaks_a_rule(found, passed, said, monkeypatch):
    def measure(*_, **__):
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(command_rules, "measure", measure)
    outcome = SimpleNamespace(passed=True, detail="exact", elf="forward.elf")
    phase._check_commands(outcome, RULES, None, None, 1, None)
    assert outcome.passed is passed and said in outcome.detail
