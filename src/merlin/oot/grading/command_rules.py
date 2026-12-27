"""Check the commands that a graded program really issued against the order, fence and address rules of its design.

The functional simulator finishes each command at once, and the grading harness adds a fence of its own after the
call. A program with a missing fence is therefore exact there and wrong on the hardware.
"""

import subprocess
from pathlib import Path

from merlin.contracts import load_design
from merlin.infra import spike_commands
from merlin.oot import designs
from merlin.oot.grading import rtlchecks
from merlin.oot.grading.host_work import replay
from merlin.oot.grading.input import design_path


def declared(target: str, design: Path | None = None):
    """The facts and the protocol of the target's design, or None when it declares no protocol."""
    if designs.find(target, rtlchecks.PROTOCOL_FILE, design)[0] is None:
        return None
    protocol = rtlchecks.protocol_for(target, design)
    spec = load_design(design_path(target, design))
    memories = {name: spec.software["memories"][name] for name in ("scratchpad", "accumulator")}
    row = {name: memory["address_unit"]["bytes"] for name, memory in memories.items()}
    return rtlchecks.RtlFacts(
        path="", sha256=spec.sha256,
        functs={mode["match"] >> 25: mode["id"] for mode in spec.isa["instructions"]
                if mode["match"] & 0x7F == protocol.opcode},
        scratchpad_rows=memories["scratchpad"]["bytes"] // row["scratchpad"],
        accumulator_rows=memories["accumulator"]["bytes"] // row["accumulator"],
        dim=memories["scratchpad"]["row_elements"],
        input_bytes=row["scratchpad"] // memories["scratchpad"]["row_elements"],
        accumulator_bytes=row["accumulator"] // memories["accumulator"]["row_elements"],
        accumulator_banks=memories["accumulator"]["banks"],
    ), protocol


def problem(events: list[dict], rules) -> str | None:
    """What is wrong with the commands in ``events``, and what to change."""
    facts, protocol = rules
    trace = rtlchecks.Trace("forward", events=events, returned=True)
    commands = rtlchecks.decode(trace, facts, protocol)
    checks = [
        rtlchecks.check_local_address_bounds(commands, facts, protocol),
        rtlchecks.check_preload_before_compute(commands, protocol),
        rtlchecks.check_config_before_use(commands, protocol),
        rtlchecks.check_fence_before_return(trace, commands, facts, protocol),
        rtlchecks.check_load_order(commands, events, facts, protocol),
        rtlchecks.check_accumulator_adder(commands, events, facts, protocol),
        rtlchecks.check_store_activation(commands, protocol),
    ]
    return "; ".join(f"{check.message} (fix: {check.fix_hint})" for check in checks if check.status == "fail") or None


def measure(engine, tools, elf: Path, rules, *, timeout: float, isa=None) -> str | None:
    """Rerun a linked whole-phase ELF on functional Spike and return the :func:`problem` with its commands."""
    symbols = subprocess.run([tools.bin / rtlchecks.NM, elf], capture_output=True, text=True, check=True).stdout
    entry = next(int(row[0], 16) for row in map(str.split, symbols.splitlines()) if row[-1] == "forward")
    events = replay(engine, tools, elf, spike_commands.__name__, [entry, rules[1].opcode], timeout=timeout, isa=isa)
    return "the program did not return" if events is None else problem(events, rules)
