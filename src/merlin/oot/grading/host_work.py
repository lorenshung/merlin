"""Limit the host arithmetic and data traffic of a program that uses the accelerator.

A compiler can issue the accelerator's commands and still compute on the host: outputs are exact, and skipping the
commands still breaks them. The functional Spike log shows the difference. A value is program data when it comes from
an input, an output or writable memory, or is computed from such a value. Host instructions that compute on program
data, and host accesses that move it, are counted against the elements the program returns. Addresses, loop counters
and command operands are not program data, so issuing commands is free.

A program with float inputs or outputs around integer tensors makes the host convert them. :func:`conversions` reads
that work from the source program, and it does not count against the limits.

A design's software view may state its own limits (:func:`limits`). The defaults are those of the mlsys27
host-compute audit, which counted the emitted LLVM instead and has no such allowance.
"""

import math
import re
import subprocess
from pathlib import Path
from threading import Timer
from typing import NamedTuple

from xdsl.dialects import arith, tensor
from xdsl.dialects.builtin import AnyFloat, IntegerType
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block

from merlin.infra.spike_log import commit_body, record_body, register_writes
from merlin.oot.grading.rtlchecks import NM

READELF = NM.removesuffix("nm") + "readelf"

SIZES = {"b": 1, "h": 2, "w": 4, "d": 8}
ACCESS = re.compile(r"(?:c\.)?(f?[ls])([bhwd])u?(?:sp)?")
REGISTER = re.compile(r"\b(?:zero|ra|sp|gp|tp|f?[ast]\d+)\b")
# Moves, comparisons and control flow carry data without computing a new value.
UNCOUNTED = re.compile(r"(?:c\.)?(?:mv|sext\.w|slt.*|s(?:eqz|nez|ltz|gtz)|b.*|j.*|ret|f(?:mv|abs|sgnj|eq|lt|le)\..*)")
FRESH = {"c.mv", "c.li", "c.lui", "c.addi4spn"}

# Host instructions for each step of a conversion. RISC-V rounds to an integral float with two conversions.
SCALE_STEPS = {"arith.mulf", "arith.divf", "arith.addf", "arith.subf"}
CONVERSION_STEPS = {
    **dict.fromkeys(SCALE_STEPS, 1), "arith.sitofp": 1, "arith.fptosi": 1, "math.roundeven": 2,
    "arith.select": 1, "arith.maximumf": 1, "arith.minimumf": 1, "arith.cmpf": 0,
}


class HostWork(NamedTuple):
    arithmetic: int = 0
    floating: int = 0
    data_bytes: int = 0


class Limits(NamedTuple):
    """The most host work a program may do for each element, or byte, it returns."""

    arithmetic_per_element: float = 1.0
    float_per_element: float = 0.25
    data_bytes_per_output_byte: float = 0.5


def limits(design) -> Limits:
    """The limits for ``design``: each one its ``host_work_limits`` states, and the default for the others."""
    return Limits(**design.software.get("host_work_limits", {}))


def count(lines, entry, constants, data) -> HostWork:
    """Count one call of the function at ``entry``. ``constants`` and ``data`` are lists of address ranges."""

    def within(address, ranges):
        return any(low <= address < high for low, high in ranges)

    tainted, spilled = set(), {}
    arithmetic = floating = data_bytes = 0
    ra = sp = top = back = None
    name, operands = "", []
    for line in lines:
        body = record_body(line)
        record = commit_body(body)
        if record is None:
            if body.startswith("0x"):
                fields = body.split(None, 3)
                if back is None and int(fields[0], 16) == entry:
                    back, top = ra, sp
                elif back is not None and int(fields[0], 16) == back:
                    return HostWork(arithmetic, floating, data_bytes)
                name = fields[2] if len(fields) > 2 else ""
                operands = REGISTER.findall(fields[3]) if len(fields) > 3 else []
            continue
        for register, value in register_writes(record.effects):
            ra, sp = (value if register == 1 else ra), (value if register == 2 else sp)
        if back is None:
            continue
        if name.startswith("v"):
            raise ValueError(f"host work cannot be counted for the vector instruction {name}")
        if (access := ACCESS.fullmatch(name)) and "mem" in record.effects:
            address = int(record.effects[record.effects.index("mem") + 1], 16)
            on_stack = sp <= address < top
            constant = within(address, constants) and not within(address, data)
            if not on_stack and not constant:
                data_bytes += SIZES[access[2]]
            if access[1].endswith("s"):
                if on_stack:
                    spilled[address] = operands[0] in tainted
                continue
            carries = spilled.get(address, True) if on_stack else not constant
        elif not operands or not any(effect[0] in "xf" for effect in record.effects):
            continue
        else:
            # A compressed instruction that names its destination once also reads it.
            in_place = name.startswith("c.") and len(operands) < 3 and name not in FRESH
            carries = not tainted.isdisjoint(operands if in_place else operands[1:])
            if carries and not UNCOUNTED.fullmatch(name):
                arithmetic += 1
                floating += name.startswith("f")
        (tainted.add if carries else tainted.discard)(operands[0])
    raise ValueError("the program did not return")


def _step(op, source) -> int | None:
    """Count the instructions per element when ``op`` only scales, rounds, clamps or casts ``source``."""
    block = op.body.block
    moving = {arg for arg, value in zip(block.args, op.inputs) if value is source}
    instructions = 0
    for inner in block.ops:
        reads = sum(operand in moving for operand in inner.operands)
        if not reads or isinstance(inner, YieldOp):
            continue
        if inner.name not in CONVERSION_STEPS or (inner.name in SCALE_STEPS and reads != 1):
            return None
        instructions += CONVERSION_STEPS[inner.name]
        moving.update(inner.results)
    return instructions


def _conversion(value):
    """Walk back from ``value`` to the integer tensor or argument it converts. Returns that and its instructions."""
    instructions = 0
    while True:
        op = value.owner
        if not isinstance(op, GenericOp):
            return None
        sources = [i for i in op.inputs if not isinstance(i.owner, (arith.ConstantOp, tensor.SplatOp))]
        if len(sources) != 1 or sources[0].type.get_shape() != value.type.get_shape():
            return None
        step = _step(op, sources[0])
        if step is None:
            return None
        value, instructions = sources[0], instructions + step
        if isinstance(value.owner, Block) or isinstance(value.type.element_type, IntegerType):
            return value, instructions


def conversions(function) -> HostWork:
    """Count the host work that converts float inputs to integer tensors and integer tensors to float outputs."""

    def element(value):
        return value.type.element_type

    block = function.body.block
    integers = [op.results[0] for op in block.ops
                if isinstance(op, GenericOp) and isinstance(element(op.results[0]), IntegerType)]
    floats = [value for value in dict.fromkeys(block.last_op.operands) if isinstance(element(value), AnyFloat)]
    instructions = data_bytes = 0
    for value in integers + floats:
        found = _conversion(value)
        if found is None or isinstance(element(found[0]), IntegerType) == isinstance(element(value), IntegerType):
            continue
        source, steps = found
        elements = math.prod(value.type.get_shape())
        instructions += elements * steps
        data_bytes += elements * (element(source).bitwidth + element(value).bitwidth) // 8
    return HostWork(instructions, instructions, data_bytes)


def problem(work: HostWork, allowed: Limits, elements: int, element_bytes: int,
            converting: HostWork = HostWork()) -> str | None:
    """Say which ``allowed`` limits ``work`` exceeds, less ``converting``, for a program that returns ``elements``."""
    work = HostWork(*(max(0, done - free) for done, free in zip(work, converting)))
    rows = [
        (work.arithmetic / elements, allowed.arithmetic_per_element,
         "host arithmetic operations on data per output element"),
        (work.floating / elements, allowed.float_per_element, "host floating-point operations per output element"),
        (work.data_bytes / (elements * element_bytes), allowed.data_bytes_per_output_byte,
         "bytes of data moved by the host per output byte"),
    ]
    over = [f"{rate:.2f} {what} (limit {limit})" for rate, limit, what in rows if rate > limit]
    return "; ".join(over) or None


def layout(symbols: str, sections: str):
    """Read the entry, the read-only ranges and the harness's tensors from ``nm -n`` and ``readelf -SW``.

    Section flags decide what is read-only: ``nm`` also marks ``__global_pointer$`` R, inside writable memory.
    """
    rows = [(int(row[0], 16), row[2]) for row in map(str.split, symbols.splitlines()) if len(row) == 3]
    entry = next(address for address, name in rows if name == "forward")
    data = [(low, high) for (low, name), (high, _) in zip(rows, rows[1:]) if re.fullmatch(r"merlin_arg\d+", name)]
    constants = []
    row = r"\] \S+ +[A-Z_]+ +([0-9a-f]+) [0-9a-f]+ ([0-9a-f]+) [0-9a-f]+ +([A-Zop]*) "
    for address, size, flags in re.findall(row, sections):
        if "A" in flags and "W" not in flags:
            constants.append((int(address, 16), int(address, 16) + int(size, 16)))
    return entry, constants, data


def measure(engine, tools, elf: Path, *, timeout: float, isa=None) -> HostWork:
    """Rerun a linked whole-phase ELF on functional Spike and count what ``forward`` does on the host."""
    command = engine.command(tools, elf, isa=isa)
    symbols, sections = (
        subprocess.run([tools.bin / tool, option, elf], capture_output=True, text=True, check=True).stdout
        for tool, option in ((NM, "-n"), (READELF, "-SW"))
    )
    with engine.hold(label="host work"), subprocess.Popen(
        [command[0], "-l", "--log-commits", *command[1:]], cwd=elf.parent, stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE, text=True, errors="replace",
    ) as process:
        watchdog = Timer(timeout, process.kill)
        watchdog.start()
        try:
            return count(process.stderr, *layout(symbols, sections))
        finally:
            watchdog.cancel()
            process.kill()
