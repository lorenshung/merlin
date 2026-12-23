"""Find linear tensor regions among the operations that no contraction or elementwise region may absorb."""

from heapq import heappop, heappush

import numpy as np
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.func import ReturnOp
from xdsl.ir import Block, BlockArgument, Operation

from merlin.compiler.discovery.convolution_window import match
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, _check_tensor_body
from merlin.compiler.interface.regions import decode, matches
from merlin.compiler.interface.tiles import SOURCE
from merlin.compiler.normalize.canonical import pure
from merlin.compiler.normalize.fusion import contraction

SEARCH_LIMIT = 64


def _top(op, block):
    while op.parent_block() is not block:
        op = op.parent_op()
    return op


def _reads(op):
    """Values ``op`` takes from outside itself, including those its nested regions capture."""
    return dict.fromkeys(value for child in op.walk() for value in child.operands if not op.is_ancestor(value.owner))


def _constant(value):
    pending, seen = [value.owner], set()
    while pending:
        owner = pending.pop()
        if not isinstance(owner, Operation) or not pure(owner):
            return False
        if owner not in seen:
            seen.add(owner)
            pending.extend(read.owner for read in _reads(owner))
    return True


def _users(op):
    return {_top(use.operation, op.parent_block()) for result in op.results for use in result.uses}


def computation(members):
    """Clone ``members`` (program order, root last) and the constants they read.

    Returns the values the region reads, its body, and the source of each cloned operation.
    """
    block, values, operands, sources = Block(), {}, [], {}

    def clone(op):
        for value in _reads(op):
            if value in values:
                continue
            if _constant(value):
                clone(value.owner)
            else:
                values[value] = block.insert_arg(value.type, len(block.args))
                operands.append(value)
        copy = op.clone(values)
        block.add_op(copy)
        sources[copy] = op

    for op in members:
        clone(op)
    block.add_op(ReturnOp(*(values[result] for result in members[-1].results)))
    return operands, block, sources


def _decode(design, operands, block):
    if not all(isinstance(value.type, TensorType) for value in operands):
        raise InterfaceError("a region reads whole tensors")
    _check_tensor_body(block)
    return decode(design, block)


def _grow(root, position, excluded):
    """The root and the producers that only this region reads, in program order.

    The latest producer is visited first, so all its readers are already decided.
    """
    members, seen, pending = {root}, {root}, []

    def visit(op):
        for value in _reads(op):
            if value.owner in position and value.owner not in seen:
                seen.add(value.owner)
                heappush(pending, (-position[value.owner], value.owner))

    visit(root)
    while pending and len(members) < SEARCH_LIMIT:
        op = heappop(pending)[1]
        if op not in excluded and pure(op) and _users(op) <= members and not _constant(op.results[0]):
            members.add(op)
            visit(op)
    return sorted(members, key=position.__getitem__)


def _largest(design, names, root, position, taken):
    """The largest body rooted at ``root`` that decodes and matches one of the rows ``names``."""
    excluded = set(taken)
    while True:
        members = _grow(root, position, excluded)
        operands, block, sources = computation(members)
        refused = None
        try:
            decoded = _decode(design, operands, block)
            admitted = matches(design, decoded, [value.type for value in operands])
            if name := next((name for name in admitted if name in names), None):
                return name, decoded[0], members, operands
        except InterfaceError as error:
            if (op := getattr(error, "op", None)) is not None:
                refused = sources.get(_top(op, block))
        if len(members) == 1:
            return None
        excluded.add(refused if refused in members[:-1] else members[0])


def _is_copy(design, op):
    operands, block, _ = computation([op])
    try:
        return all(result.exit == "copy" for result in _decode(design, operands, block))
    except InterfaceError:
        return False


def _is_free(region, operands, returned):
    """Whether the host has nothing to compute or move.

    That holds for a constant, and for a result that already lies in place in one input. Returning
    either still writes a result, unless the program computed the input itself.
    """
    linear = region.linear
    in_place = region.exit == "copy" and (not linear.row.size or linear.row.size == linear.rows
        and np.array_equal(linear.row, linear.column) and (linear.operand == linear.operand[0]).all())
    return in_place and not (returned and all(isinstance(value, BlockArgument) for value in operands))


def _claimed(ops, reports):
    """Contractions, the chains and elementwise regions already found, and the views a direct convolution retraces."""
    taken = {op for op in ops if contraction(op) or ir.op_name(op) == SOURCE}
    for report in reports:
        direct = report.get("direct_convolutions", ())
        for row in (*report["regions"], *direct, *report.get("elementwise", ())):
            taken.update(ops[index] for index in row["ops"])
        for row in direct:
            product = ops[row["ops"][0]]
            window = match(*product.inputs, product.results[0])
            pending = list(product.inputs)
            while pending:
                value = pending.pop()
                if value is not window.image and value is not window.weights and isinstance(value.owner, Operation):
                    taken.add(value.owner)
                    pending.extend(_reads(value.owner))
    return taken


def active_rows(design, supports_region):
    """The region rows the selected compiler declares. A compiler that states no capability declares none."""
    if supports_region is None:
        return ()
    return tuple(name for name in design.software.get("region_mappings", {})
                 if supports_region({"kind": "region", "mapping": name}))


def linear_regions(designs, ops, reports, supports_region):
    """Disjoint regions per design name. An earlier design's regions are not offered to a later one.

    ``reports`` are the other discovery results for ``ops``. Their operations are never taken,
    nor are the copies that only feed them.
    """
    active = [(design, names) for design in designs if (names := active_rows(design, supports_region))]
    found = {}
    if not active:
        return found
    position = {op: index for index, op in enumerate(ops)}
    claimed = _claimed(ops, reports)
    for design, names in active:
        for root in reversed(ops[:-1]):
            if root in claimed or len(root.results) != 1 or not pure(root) or not (users := _users(root)):
                continue
            returned = ops[-1] in users
            if _constant(root.results[0]) and not returned:
                continue
            if users <= claimed and _is_copy(design, root):
                claimed.add(root)
                continue
            if (largest := _largest(design, names, root, position, claimed)) is None:
                continue
            name, region, members, operands = largest
            if _is_free(region, operands, returned):
                continue
            claimed.update(members)
            found.setdefault(design.name, []).append({
                "kind": "region", "ops": [position[op] for op in members], "mapping": name, "exit": region.exit,
                "parameters": {}, "original_sites": list(dict.fromkeys(
                    attr.data for op in members if (attr := op.attributes.get("prov.region_id")) is not None))})
    return found


def preserved(module, designs, supports_region):
    """Region operations that pointwise fusion would otherwise hide from the placement search."""
    from merlin.compiler.discovery import discover

    active = [design for design in designs if active_rows(design, supports_region)]
    if not active:
        return set()
    ops = list(ir.entry_function(module).body.block.ops)
    reports = [discover(design, module, regions_only=True) for design in designs]
    return {id(ops[index]) for rows in linear_regions(active, ops, reports, supports_region).values()
            for row in rows for index in row["ops"]}
