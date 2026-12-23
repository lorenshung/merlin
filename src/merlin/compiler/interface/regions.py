"""Decode a pure tensor body into the weighted sums it computes, and draw bodies of that form.

``decode`` runs a body on symbolic inputs. An element is a sum of input elements plus a constant until a scalar operation
makes it anything else. The scalar operations from there on are a tail over that sum, admitted only when it equals a
declared readout on every value the sum can reach. Known values, tails and movement are evaluated with the semantics of
``verification.reference``. Whatever cannot be shown exact raises ``RegionRefused``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import (
    AffineMapAttr, DenseIntOrFPElementsAttr, FixedBitwidthType, Float32Type, Float64Type, FloatAttr, IndexType,
    IntegerAttr, IntegerType, TensorType, f32, i1, i8,
)
from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, ReduceOp, YieldOp
from xdsl.dialects import math as xmath
from xdsl.ir import Block
from xdsl.ir import Region as Body
from xdsl.ir.affine import AffineDimExpr, AffineExpr, AffineMap

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.structured import _tensor_map
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.arithmetic import evaluate_scalar, signed_bounds
from merlin.contracts.numerics.readout import SCALED
from merlin.contracts.numerics.regions import OPAQUE
from merlin.verification import reference

COPY = "copy"
MAX_ELEMENTS = 1 << 24  # terms, elements or loop iterations one value may hold
TAIL_VALUES = 1 << 20  # sums a tail is evaluated on one by one

_MANTISSA = {Float32Type: 24, Float64Type: 53}
_CONVERSIONS = {
    "arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast", "arith.index_castui", "arith.sitofp",
    "arith.uitofp", "arith.fptosi", "arith.extf", "arith.truncf", "math.roundeven", "math.round", "math.floor",
    "math.ceil", "math.trunc",
}
_UNSIGNED = {"arith.extui", "arith.index_castui", "arith.uitofp"}
# Monotone in the operand that is not constant. The integer ones also have to stay in range.
_MONOTONE = {
    "arith.extsi", "arith.sitofp", "arith.fptosi", "arith.extf", "arith.truncf", "arith.negf", "arith.addf",
    "arith.subf", "arith.mulf", "arith.maximumf", "arith.minimumf", "arith.maxnumf", "arith.minnumf", "arith.maxsi",
    "arith.minsi", "math.roundeven", "math.round", "math.floor", "math.ceil", "math.trunc",
}
_MONOTONE_IN_RANGE = {"arith.addi": np.add, "arith.subi": np.subtract, "arith.trunci": lambda value: value}
_ORDERED = {"arith.cmpi": range(2, 6), "arith.cmpf": (*range(2, 6), *range(9, 13))}


class RegionRefused(InterfaceError):
    """A body or region outside the declared linear regions, with a short reason code."""

    def __init__(self, code, op=None, detail=""):
        self.code, self.op = code, op
        super().__init__(": ".join(str(part) for part in (code, getattr(op, "name", None), detail) if part))


@dataclass(frozen=True)
class Linear:
    """``rows`` sums in row-major order. Terms are sorted by row and merged, with no zero weights."""

    rows: int
    row: np.ndarray
    operand: np.ndarray
    column: np.ndarray
    weight: np.ndarray
    constant: np.ndarray

    @property
    def known(self):
        return not self.row.size


@dataclass(frozen=True)
class Region:
    """One dispatch result. ``linear.constant`` has the result's own type for a copy and is int64 for a sum."""

    linear: Linear
    result: TensorType
    exit: str
    scale: np.ndarray | None
    relu: bool


@dataclass(frozen=True)
class Access:
    """Source index = matrix @ (output dims + taps) + offset. Outside the source it contributes nothing."""

    operand: int
    matrix: tuple[tuple[int, ...], ...]
    offset: tuple[int, ...]
    weight: int = 1


@dataclass(frozen=True)
class _Step:
    """A tail operation. Each argument is another step, one constant per row, or None for the sum itself."""

    op: object
    args: tuple


@dataclass(frozen=True)
class _Value:
    linear: Linear
    tail: _Step | None = None
    shift: int = 0  # the value is the sum divided by 2**shift
    wraps: bool = False  # the sum is exact only modulo the accumulator width

    @property
    def known(self):
        return self.tail is None and self.linear.known


@dataclass(frozen=True)
class _Case:
    """Rows sharing tail constants, the sums that decide them, and the tail's value on each."""

    rows: np.ndarray
    sums: np.ndarray
    values: np.ndarray
    gain: float


def _bounded(size, op=None):
    if size > MAX_ELEMENTS:
        raise RegionRefused("oversize", op, size)


def _known(constant):
    none = np.zeros(0, np.int64)
    constant = np.ravel(constant)
    return Linear(constant.size, none, none, none, none, constant)


def _integers(constant):
    """The same values as int64, or None when they are not all integers."""
    if constant.dtype.kind in "iub":
        return constant.astype(np.int64, copy=False)
    wide = constant.astype(np.float64)
    exact = (np.abs(wide) <= 2.0**53) & (wide == np.rint(wide))
    return wide.astype(np.int64) if exact.all() else None


def _dyadic(value):
    """The value over integer sums, or None when a constant is not an integer over a power of two."""
    constant, shift = _integers(value.linear.constant), 0
    if constant is None:
        constant = _integers(value.linear.constant.astype(np.float64) * 2.0**24)
        if constant is None:
            return None
        spare = int(np.bitwise_or.reduce(constant))
        shift = max(0, 24 - (spare & -spare).bit_length() + 1)
        constant >>= 24 - shift
    return replace(value, linear=replace(value.linear, weight=value.linear.weight << shift, constant=constant),
                   shift=value.shift + shift)


def _aligned(values):
    """The values as sums over one power of two, or None."""
    values = [_dyadic(value) for value in values]
    if any(value is None for value in values):
        return None
    shift = max(value.shift for value in values)
    return [replace(value, shift=shift, linear=_multiply(
        value.linear, np.full(value.linear.rows, 1 << shift - value.shift))) for value in values]


def _alike(values):
    """The values with constants of one type and one power of two, or None."""
    same = len({(value.linear.constant.dtype, value.shift) for value in values}) == 1
    return values if same else _aligned(values)


def _collect(rows, terms, constant):
    """Sort (row, operand, column, weight) terms and merge repeated ones."""
    row, operand, column, weight = terms
    _bounded(row.size)
    if row.size:
        key = (row * (operand.max() + 1) + operand) * (column.max() + 1) + column
        if (key[1:] <= key[:-1]).any():
            order = np.argsort(key, kind="stable")
            key = key[order]
            start = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
            row, operand, column = (part[order[start]] for part in (row, operand, column))
            weight = np.add.reduceat(weight[order], start)
        if not weight.all():
            row, operand, column, weight = (part[weight != 0] for part in (row, operand, column, weight))
    return Linear(rows, row, operand, column, weight, constant)


def _terms(linear):
    return linear.row, linear.operand, linear.column, linear.weight


def _join(parts, constant, rows=None, shifts=None):
    """Put the terms of several sums side by side, each shifted to its own rows."""
    shifts = shifts or [0] * len(parts)
    columns = [list(column) for column in zip(*map(_terms, parts))]
    columns[0] = [row + shift for row, shift in zip(columns[0], shifts)]
    return _collect(rows or parts[0].rows, [np.concatenate(column) for column in columns], constant)


def _add(left, right):
    return _join([left, right], left.constant + right.constant)


def _multiply(linear, factor):
    largest = max(np.abs(part).max(initial=0) for part in (linear.weight, linear.constant))
    if float(largest) * float(np.abs(factor).max(initial=0)) >= 2.0**62:
        raise RegionRefused("may_wrap")
    row, operand, column, weight = _terms(linear)
    return _collect(linear.rows, (row, operand, column, weight * factor[row]), linear.constant * factor)


def _take(linear, rows):
    if linear.known:
        return _known(linear.constant[rows])
    counts = np.bincount(linear.row, minlength=linear.rows)
    starts, counts = (np.cumsum(counts) - counts)[rows], counts[rows]
    total = int(counts.sum())
    _bounded(total)
    at = np.arange(total) + np.repeat(starts - np.cumsum(counts) + counts, counts)
    return Linear(rows.size, np.repeat(np.arange(rows.size), counts), linear.operand[at], linear.column[at],
                  linear.weight[at], linear.constant[rows])


def _keep(linear, mask):
    at = mask[linear.row]
    return replace(linear, **{name: getattr(linear, name)[at] for name in ("row", "operand", "column", "weight")})


def _same(left, right):
    """Whether two values start from the same sum."""
    return left.linear is right.linear or (left.shift, left.wraps) == (right.shift, right.wraps) and all(
        np.array_equal(getattr(left.linear, name), getattr(right.linear, name))
        for name in ("rows", "row", "operand", "column", "weight", "constant"))


def _steps(tail, found=None):
    """Every distinct step and constant of a tail, arguments first."""
    found = {} if found is None else found
    if tail is not None and id(tail) not in found:
        for arg in tail.args if isinstance(tail, _Step) else ():
            _steps(arg, found)
        found[id(tail)] = tail
    return found


def _index_tail(tail, rows):
    """Select rows of every constant in a tail."""
    built = {id(None): None}
    for key, node in _steps(tail).items():
        built[key] = replace(node, args=tuple(built[id(arg)] for arg in node.args)) if isinstance(node, _Step) else node[rows]
    return built[id(tail)]


def _take_value(value, rows):
    return replace(value, linear=_take(value.linear, rows), tail=_index_tail(value.tail, rows))


def _shape(typ):
    return tuple(typ.get_shape()) if isinstance(typ, TensorType) else ()


def _size(typ):
    shape = _shape(typ)
    if min(shape, default=1) < 1:
        raise RegionRefused("unsupported_shape", detail=shape)
    size = math.prod(shape)
    _bounded(size)
    return size


def _element(typ):
    return typ.element_type if isinstance(typ, TensorType) else typ


def _storage(element):
    try:
        return reference.storage_dtype(str(element))
    except reference.ReferenceError as error:
        raise RegionRefused("unsupported_type", detail=error) from error


def _range(element):
    """The integers an element type holds exactly, or None."""
    if isinstance(element, IndexType):
        return signed_bounds(64)
    if isinstance(element, IntegerType) and element != i1:
        return signed_bounds(element.width.data)
    if type(element) in _MANTISSA:
        limit = 1 << _MANTISSA[type(element)]
        return -limit, limit
    return None


def _evaluate(op, args):
    """One operation under the reference semantics. Results that are poison or not finite are refused."""
    args = [np.asarray(arg, _storage(_element(operand.type))) for arg, operand in zip(args, op.operands, strict=True)]
    source = _element(op.operands[0].type) if args else None
    result = _element(op.results[0].type)
    if (op.name == "arith.fptosi" and not _within(np.trunc(args[0].astype(np.float64)), _range(result))
            or op.name == "arith.cmpi" and op.predicate.value.data > 5 and min(arg.min() for arg in args) < 0
            or op.name in ("arith.extsi", "arith.trunci") and i1 in (source, result)):
        raise RegionRefused("undefined_value", op)
    try:
        value = reference.evaluate_op(op, dict(zip(map(id, op.operands), args)))[0]
    except reference.ReferenceError as error:
        raise RegionRefused("unsupported_operation", op, error) from error
    if (value.dtype.kind not in "iub" and not np.isfinite(value).all()
            and all(arg.dtype.kind in "iub" or np.isfinite(arg).all() for arg in args)):
        raise RegionRefused("undefined_value", op)
    return value


def _within(values, bounds):
    return bounds is not None and bool(((values >= bounds[0]) & (values <= bounds[1])).all())


def _run(value, sums):
    """What a value and every step of its tail are for each of ``sums``, by step identity."""
    tail = value.tail
    values = {id(None): np.ldexp(sums, -value.shift) if value.shift else sums}
    for key, node in _steps(tail).items():
        values[key] = _evaluate(node.op, [values[id(arg)] for arg in node.args]) if isinstance(node, _Step) else node
    return values


def _is_clamp(step):
    """``select(x < c, c, x)`` and its variants: the larger or the smaller of two values."""
    condition, *chosen = step.args
    return (isinstance(condition, _Step) and condition.op.predicate.value.data in _ORDERED.get(condition.op.name, ())
            and {id(arg) for arg in condition.args} == {id(arg) for arg in chosen})


def _is_monotone(value, ends):
    """Whether every step of the tail is monotone in the sum between its two extreme values."""
    values = _run(value, ends)
    for node in _steps(value.tail).values():
        if not isinstance(node, _Step) or node.op.name in _ORDERED:
            continue
        name = node.op.name
        varying = [arg for arg in node.args if not isinstance(arg, np.ndarray)]
        if name == "arith.select":
            monotone = _is_clamp(node)
        elif name in _MONOTONE_IN_RANGE:
            exact = _MONOTONE_IN_RANGE[name](*(np.asarray(values[id(arg)], np.int64) for arg in node.args))
            monotone = len(varying) == 1 and np.array_equal(exact, values[id(node)])
        else:
            monotone = len(varying) == 1 and (
                name in _MONOTONE or name == "arith.divf" and isinstance(node.args[1], np.ndarray))
        if not monotone:
            return False
    return True


def _deciding(value, low, high):
    """The ends of every run of sums on which a monotone tail is constant.

    A monotone readout that agrees with the tail at both ends of each run agrees on the whole interval.
    """
    def result(sums):
        return _run(value, sums)[id(value.tail)].astype(np.int64)

    first, last = result(np.array([low, high]))
    sign = 1 if first <= last else -1
    if abs(int(last) - int(first)) >= TAIL_VALUES:
        raise RegionRefused("tail_domain", value.tail.op)
    level = np.arange(sign * first + 1, sign * last + 1)
    below, above = np.full(level.size, low), np.full(level.size, high)
    while (above - below > 1).any():
        middle = (below + above) // 2
        reached = sign * result(middle) >= level
        below, above = np.where(reached, below, middle), np.where(reached, middle, above)
    return np.unique(np.concatenate(([low, high], below, above)))


def _gain(tail):
    """The factor a tail multiplies its sum by, ignoring rounding, offsets and clamps."""
    if not isinstance(tail, _Step):
        return 1.0
    source = next(arg for arg in reversed(tail.args) if not isinstance(arg, np.ndarray))
    gain = _gain(source)
    factor = next((float(arg.item()) for arg in tail.args if isinstance(arg, np.ndarray)), 1.0)
    return {"arith.mulf": gain * factor, "arith.divf": gain / (factor or 1.0), "arith.negf": -gain}.get(tail.op.name, gain)


class _Decoder:
    def __init__(self, design, block):
        self.numerics, self.software = design.numerics, design.software
        self.inputs = [_element(arg.type) for arg in block.args]
        bounds = [_range(e) if isinstance(e, IntegerType) else None for e in self.inputs]
        self.low, self.high = np.array([b or (np.nan, np.nan) for b in bounds] or np.empty((0, 2)), np.float64).T
        self.wrapping = {IntegerType(bits) for bits in _wrapping_widths(design)}
        self.env = {}
        for operand, arg in enumerate(block.args):
            rows = np.arange(_size(arg.type))
            self.env[arg] = _Value(Linear(rows.size, rows, np.full(rows.size, operand), rows,
                                          np.ones(rows.size, np.int64), np.zeros(rows.size, _storage(_element(arg.type)))))

    def interval(self, linear):
        """Each row's smallest and largest sum over all input values. NaN when an input is not an integer."""
        low, high = linear.weight * self.low[linear.operand], linear.weight * self.high[linear.operand]
        return (linear.constant + np.bincount(linear.row, np.minimum(low, high), linear.rows),
                linear.constant + np.bincount(linear.row, np.maximum(low, high), linear.rows))

    def settle(self, linear, element, op, *, shift=0, wraps=False):
        """Admit an exact sum, or one that wraps as the accumulator does. None when a float would round."""
        if not wraps and shift <= 64 and all(_within(side, _range(element)) for side in self.interval(linear)):
            return _Value(linear, shift=shift)
        if element in self.wrapping and not np.isnan(self.interval(linear)[0]).any():
            return _Value(linear, wraps=True)
        if isinstance(element, (IntegerType, IndexType)):
            raise RegionRefused("may_wrap", op)
        return None

    def scalar(self, op, args):
        """Apply one operation element by element."""
        if len(op.results) != 1 or op.regions:
            raise RegionRefused("unsupported_operation", op)
        if all(arg.known for arg in args):
            return _Value(_known(_evaluate(op, [arg.linear.constant for arg in args])))
        summed = self.summed(op, args) if all(arg.tail is None for arg in args) else None
        if summed is not None:
            return summed
        base, *others = (arg for arg in args if not arg.known)
        if not all(_same(arg, base) for arg in others):
            raise RegionRefused("not_linear", op)
        if op.name in ("arith.bitcast", "math.copysign"):  # would observe the sign of a zero sum
            raise RegionRefused("unsupported_operation", op)
        return replace(base, tail=_Step(op, tuple(arg.linear.constant if arg.known else arg.tail for arg in args)))

    def summed(self, op, args):
        """The result as a sum again, or None."""
        name, element = op.name, _element(op.results[0].type)
        wraps = any(arg.wraps for arg in args)
        if name in _CONVERSIONS:
            value, = args
            if wraps:
                return None
            low, high = self.interval(value.linear)
            exact = _within(low, _range(element)) and _within(high, _range(element))
            if value.shift and name not in ("arith.extf", "arith.truncf") or name in _UNSIGNED and (low < 0).any():
                return None
            return value if exact else None
        if name == "arith.select":
            condition, *parts = args
            parts = _alike(parts)
            if not condition.known or parts is None:
                return None
            mask = condition.linear.constant.astype(bool)
            constant = np.where(mask, *(part.linear.constant for part in parts))
            linear = _join([_keep(part.linear, m) for part, m in zip(parts, (mask, ~mask))], constant)
            return _Value(linear, shift=parts[0].shift, wraps=wraps)
        if name in ("arith.muli", "arith.mulf", "arith.divf"):
            *_, factor = args = sorted(args, key=lambda arg: arg.known) if name != "arith.divf" else args
            if not factor.known:
                raise RegionRefused("product_of_inputs", op)
            if name == "arith.divf":
                constant = factor.linear.constant.astype(np.float64)
                if not (np.abs(np.frexp(constant)[0]) == 0.5).all():
                    return None
                args = [args[0], _Value(_known(1 / constant))]
            parts = [_dyadic(arg) for arg in args]
            if any(part is None for part in parts):
                return None
            total = _multiply(parts[0].linear, parts[1].linear.constant)
            return self.settle(total, element, op, shift=sum(part.shift for part in parts), wraps=wraps)
        if name not in ("arith.addi", "arith.addf", "arith.subi", "arith.subf", "arith.negf"):
            return None
        parts = _aligned(args)
        if parts is None:
            return None
        total = parts[-1].linear
        if name not in ("arith.addi", "arith.addf"):
            total = _multiply(total, np.full(total.rows, -1))
        if len(parts) == 2:
            total = _add(parts[0].linear, total)
        return self.settle(total, element, op, shift=parts[0].shift, wraps=wraps)

    def extract(self, op, source, indices):
        if not all(index.known for index in indices):
            raise RegionRefused("data_dependent_index", op)
        shape = _shape(op.operands[0].type)
        return _take_value(source, self.positions([index.linear.constant for index in indices], shape, op))

    @staticmethod
    def positions(indices, shape, op):
        try:
            return np.ravel_multi_index(tuple(indices), shape) if shape else np.zeros(1, np.int64)
        except ValueError as error:
            raise RegionRefused("index_out_of_bounds", op) from error

    def structured(self, op):
        """Run a loop nest over its whole iteration space at once."""
        if isinstance(op, ReduceOp):
            rank = len(_shape(op.operands[0].type))
            reduced = set(op.dimensions.get_values())
            kept = AffineMap(rank, 0, tuple(AffineExpr.dimension(i) for i in range(rank) if i not in reduced))
            count = len(op.results)
            maps, parallel = [AffineMap.identity(rank)] * count + [kept] * count, not reduced
        else:
            count = len(op.outputs)
            maps = [attr.data for attr in op.get_indexing_maps()]
            parallel = all(attr.data.value == "parallel" for attr in op.get_iterator_types())
        extents = {expr.position: size for value, indexing in zip(op.operands, maps, strict=True)
                   for expr, size in zip(indexing.results, _shape(value.type)) if isinstance(expr, AffineDimExpr)}
        if len(op.results) != count or any(m.num_symbols or m.num_dims != len(extents) for m in maps):
            raise RegionRefused("unsupported_operation", op)
        dims = tuple(extents[i] for i in range(len(extents)))
        points = math.prod(dims)
        _bounded(points, op)
        index = [axis.ravel() for axis in np.indices(dims)] if dims else []

        def at(value, indexing):
            """Element number read or written at each point, or None when they are the same."""
            shape = _shape(value.type)
            if indexing == AffineMap.identity(len(dims)) and shape == dims:
                return None
            axes = [np.broadcast_to(expr.eval(index, []), points) for expr in indexing.results]
            return np.broadcast_to(self.positions(axes, shape, op), points)

        def read(value, indexing):
            where = at(value, indexing)
            return self.env[value] if where is None else _take_value(self.env[value], where)

        body = op.regions[0].block
        outputs = body.args[-count:]
        local = {arg: read(value, indexing) for arg, value, indexing in zip(body.args, op.operands, maps)
                 if arg.uses and (parallel or arg not in outputs)}
        combiners = [] if parallel else [self.combiner(op, value, arg) for value, arg in zip(body.last_op.operands, outputs)]
        for inner in body.ops:
            if inner is body.last_op or inner in combiners:
                continue
            if isinstance(inner, IndexOp):
                local[inner.results[0]] = _Value(_known(index[inner.dim.value.data]))
                continue
            args = [local[v] if v in local else self.widen(v, points, inner) for v in inner.operands
                    if not isinstance(v.type, TensorType)]
            local[inner.results[0]] = (
                self.extract(inner, self.env[inner.operands[0]], args) if isinstance(inner, tensor.ExtractOp)
                else self.constant(inner, points) if isinstance(inner, arith.ConstantOp) else self.scalar(inner, args))
        results = []
        for i, (init, yielded, arg, indexing) in enumerate(zip(op.operands[-count:], body.last_op.operands, outputs, maps[-count:])):
            to = at(init, indexing)
            if not parallel:
                yielded = next(v for v in combiners[i].operands if v is not arg)
            value = local[yielded] if yielded in local else self.widen(yielded, points, op)
            if not parallel:
                results.append(self.reduced(op, value, np.arange(points) if to is None else to, init))
                continue
            if to is not None:
                size = _size(init.type)
                if points != size or not np.bincount(to, minlength=size).all():
                    raise RegionRefused("partial_write", op)
                value = _take_value(value, np.argsort(to))
            results.append(value)
        return results

    @staticmethod
    def combiner(op, value, accumulator):
        """The addition that folds one point into the running result."""
        add = value.owner
        if (getattr(add, "name", None) not in ("arith.addi", "arith.addf") or len(list(accumulator.uses)) != 1
                or accumulator not in add.operands or len(list(value.uses)) != 1):
            raise RegionRefused("not_linear", op)
        return add

    def reduced(self, op, value, to, init):
        """Add up points into the rows ``to``. Every partial sum has to be exact, in any order."""
        parts = _aligned([value, self.env[init]])
        if parts is None or any(part.tail is not None for part in parts):
            raise RegionRefused("not_linear", op)
        points, start = (part.linear for part in parts)
        sums = np.zeros(start.rows, np.int64)
        np.add.at(sums, to, points.constant)
        total = _add(_collect(start.rows, (to[points.row], *_terms(points)[1:]), sums), start)
        element = _element(init.type)
        partial = [bound + np.bincount(to, side(points_bound, 0), start.rows)
                   for bound, points_bound, side in zip(self.interval(start), self.interval(points), (np.minimum, np.maximum))]
        wraps = any(part.wraps for part in parts) or not all(_within(side, _range(element)) for side in partial)
        settled = self.settle(total, element, op, shift=parts[0].shift, wraps=wraps)
        if settled is None:
            raise RegionRefused("inexact_float", op)
        return settled

    def widen(self, value, points, op):
        """A scalar from outside a loop nest, at every point."""
        if value not in self.env:
            raise RegionRefused("unsupported_operation", op)
        return _take_value(self.env[value], np.zeros(points, np.int64))

    @staticmethod
    def constant(op, points):
        return _Value(_known(np.broadcast_to(np.ravel(_evaluate(op, [])), points)))

    def moved(self, op):
        """Follow element numbers through a movement operation, then gather those elements."""
        env, parts, shifts, total = {}, [], [], 0
        for value in dict.fromkeys(op.operands):
            size = _size(value.type)
            env[id(value)] = np.arange(total, total + size).reshape(_shape(value.type))
            parts.append(self.env[value])
            shifts.append(total)
            total += size
        try:
            at = np.concatenate([env[id(v)] for v in op.operands], axis=None) if op.name == "tensor.from_elements" else (
                np.ravel(reference.evaluate_op(op, env)[0]))
        except reference.ReferenceError as error:
            raise RegionRefused("unsupported_operation", op, error) from error
        only = np.searchsorted(shifts, [at.min(), at.max()], side="right") - 1
        if only[0] == only[1]:
            return _take_value(parts[only[0]], at - shifts[only[0]])
        parts = _alike(parts)
        if parts is None or any(part.tail is not None for part in parts):
            raise RegionRefused("not_linear", op)
        joined = _join([part.linear for part in parts], np.concatenate([part.linear.constant for part in parts]), total, shifts)
        return _Value(_take(joined, at), shift=parts[0].shift, wraps=any(part.wraps for part in parts))

    def run(self, op):
        sizes = [_size(value.type) for value in (*op.operands, *op.results)]
        if isinstance(op, (LinalgStructuredOperation, ReduceOp)):
            return self.structured(op)
        if op.name in ("tensor.empty", "arith.constant"):
            return [self.constant(op, sizes[-1])]
        if op.name in ("tensor.collapse_shape", "tensor.expand_shape", "tensor.cast"):
            return [self.env[op.operands[0]]]
        if op.name == "tensor.splat":
            return [self.widen(op.operands[0], sizes[-1], op)]
        if isinstance(op, tensor.ExtractOp):
            source, *indices = (self.env[value] for value in op.operands)
            return [self.extract(op, source, indices)]
        if op.name.startswith("tensor."):
            return [self.moved(op)]
        if op.name.startswith(("arith.", "math.")):
            return [self.scalar(op, [self.env[value] for value in op.operands])]
        raise RegionRefused("unsupported_operation", op)

    def cases(self, value):
        """Split rows by tail constants and pick the sums that decide each tail."""
        low, high = self.interval(value.linear)
        if np.isnan(low).any():
            raise RegionRefused("not_integer", getattr(value.tail, "op", None))
        if value.wraps:
            (bottom, top), = {_range(element) for element in self.wrapping}
            low, high = np.full_like(low, bottom), np.full_like(high, top)
        group = np.zeros(value.linear.rows, np.int64)
        for node in _steps(value.tail).values():
            if isinstance(node, np.ndarray) and (node != node[0]).any():
                part = np.unique(node, return_inverse=True)[1]
                group = np.unique(group * (part.max() + 1) + part, return_inverse=True)[1]
        order = np.argsort(group, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(group[order])) + 1)
        cases = []
        for rows in groups:
            shared = replace(value, tail=_index_tail(value.tail, rows[:1]))
            bottom, top = int(low[rows].min()), int(high[rows].max())
            if top - bottom < min(TAIL_VALUES, MAX_ELEMENTS // len(groups)):
                sums = np.arange(bottom, top + 1)
            elif shared.tail is None or _is_monotone(shared, np.array([bottom, top])):
                sums = np.array([bottom, top]) if shared.tail is None else _deciding(shared, bottom, top)
            else:
                raise RegionRefused("tail_domain", shared.tail.op)
            cases.append(_Case(rows, sums, _run(shared, sums)[id(shared.tail)], _gain(shared.tail) / 2.0**value.shift))
        return cases

    def region(self, value, result):
        """Match one result with a declared exit."""
        element = _element(result)
        cases = None
        if value.tail is not None:
            cases = self.cases(value)
            if all(np.array_equal(case.sums, case.values) for case in cases):
                value = replace(value, tail=None)
        linear = value.linear
        if value.tail is None and not value.wraps and not value.shift and self.copies(linear, element):
            return Region(replace(linear, constant=linear.constant.astype(_storage(element))), result, COPY, None, False)
        constant = _integers(linear.constant)
        if constant is None:
            raise RegionRefused("not_integer")
        linear = replace(linear, constant=constant)
        exits = {name: binding for mapping in self.software.get("region_mappings", {})
                 for name, binding in self.software.get("readout_bindings", {}).get(mapping, {}).items()}
        code = "no_readout"
        for name, binding in exits.items():
            steps, bits = self.numerics["readouts"][name]["steps"], _bits(self.numerics, self.numerics["readouts"][name]["output"])
            if element != IntegerType(bits) or steps not in ([], SCALED):
                continue
            if not steps:
                if value.tail is None:
                    return Region(linear, result, name, None, False)
            else:
                cases = cases or self.cases(value)
                divisor = int(np.gcd.reduce(np.concatenate((linear.weight, linear.constant)))) or 1
                for unit in dict.fromkeys((divisor, 1)):
                    for relu in (False, True)[:1 + ("relu_after_narrow" in binding)]:
                        scale = _scales(cases, linear.rows, unit, bits, relu)
                        if scale is not None:
                            return Region(replace(linear, weight=linear.weight // unit, constant=linear.constant // unit),
                                          result, name, scale, relu)
            code = "tail_mismatch"
        raise RegionRefused(code, getattr(value.tail, "op", None), element)

    def copies(self, linear, element):
        """Every row is one unchanged input element, or a constant of the result's own type."""
        return (isinstance(element, FixedBitwidthType) and element.bitwidth % 8 == 0
                and (isinstance(element, IntegerType) or linear.constant.dtype == _storage(element))
                and all(self.inputs[operand] == element for operand in np.unique(linear.operand))
                and (linear.weight == 1).all() and (linear.row[1:] > linear.row[:-1]).all()
                and not linear.constant[linear.row].any())


def _bits(numerics, name):
    return numerics["formats"][name]["bits"]


def _wrapping_widths(design):
    """Widths of the region accumulators whose declared addition wraps."""
    results = {row["result"] for row in design.software.get("region_mappings", {}).values()} - {OPAQUE}
    for reduction in design.numerics.get("reductions", {}).values():
        if reduction["accumulator"] in results:
            low, high = signed_bounds(_bits(design.numerics, reduction["accumulator"]))
            if evaluate_scalar(design.numerics["functions"][reduction["add"]], high, 1) == low:
                yield _bits(design.numerics, reduction["accumulator"])


def _narrow(sums, scale, bits, relu):
    """The declared scaled readout: binary32 product, round to nearest even, saturate."""
    low, high = signed_bounds(bits)
    return np.clip(np.rint(np.asarray(sums, np.float32) * np.float32(scale)), 0 if relu else low, high).astype(np.int64)


def _scales(cases, rows, unit, bits, relu):
    """One binary32 scale per row whose readout equals the tail on every case, or None."""
    scale = np.empty(rows, np.float32)
    for case in cases:
        near = np.float32(case.gain * unit)
        candidates = (near, np.nextafter(near, np.float32(0)), np.nextafter(near, np.float32(np.inf)))
        found = next((c for c in candidates if abs(float(c)) * 2.0**31 < 2.0**127
                      and np.array_equal(_narrow(case.sums // unit, c, bits, relu), case.values)), None)
        if found is None:
            return None
        scale[case.rows] = found
    return scale


def decode(design, block):
    """The regions a pure tensor body computes, one per result. Raises ``RegionRefused``."""
    decoder = _Decoder(design, block)
    for op in block.ops:
        if op is not block.last_op:
            decoder.env.update(zip(op.results, decoder.run(op), strict=True))
    return tuple(decoder.region(decoder.env[value], value.type) for value in block.last_op.operands)


def check(design, name, regions, input_types):
    """Raise ``RegionRefused`` unless the declared row admits every region."""
    row = design.software.get("region_mappings", {}).get(name)
    if row is None:
        raise RegionRefused("undeclared_mapping", detail=name)
    for region in regions:
        if row["result"] == OPAQUE or region.exit == COPY:
            if row["result"] != OPAQUE or region.exit != COPY:
                raise RegionRefused("undeclared_exit", detail=f"{name} {region.exit}")
            continue
        linear, binding = region.linear, design.software["readout_bindings"][name].get(region.exit)
        if binding is None or region.relu and "relu_after_narrow" not in binding:
            raise RegionRefused("undeclared_exit", detail=f"{name} {region.exit}")
        formats = {IntegerType(_bits(design.numerics, fmt)) for fmt in row["inputs"]}
        if any(_element(input_types[operand]) not in formats for operand in np.unique(linear.operand)):
            raise RegionRefused("input_format", detail=name)
        low, high = row["weights"]
        if not _within(linear.weight, (low, high)):
            raise RegionRefused("weight_range", detail=name)
        if row["terms"] is not None and np.bincount(linear.row).max(initial=0) > row["terms"]:
            raise RegionRefused("term_count", detail=name)


def matches(design, regions, input_types):
    """The declared rows that admit every region, in declaration order."""
    names = []
    for name in design.software.get("region_mappings", {}):
        try:
            check(design, name, regions, input_types)
        except RegionRefused:
            continue
        names.append(name)
    return names


def emit(design, result_shape, taps, accesses, input_types, *, constant=0, exit=COPY, scale=None, relu=False):
    """Build a body from affine accesses.

    A copy overlays its accesses in order on ``constant``. Any other exit adds them to ``constant`` over every tap and
    applies the declared readout. A copy without inputs is a byte tensor.
    """
    copied = exit == COPY
    if copied:
        element = _element(input_types[0]) if input_types else i8
    else:
        readout = design.numerics["readouts"][exit]
        element = IntegerType(_bits(design.numerics, readout["input"]))
    block = Block(arg_types=input_types)
    outer = Scalar(block)
    fill = arith.ConstantOp((IntegerAttr if isinstance(element, IntegerType) else FloatAttr)(constant, element))
    block.add_op(fill)
    result = outer.emit(tensor.SplatOp, fill.result, [], TensorType(element, result_shape))

    dims = (*result_shape, *taps)
    window = [outer.emit(tensor.EmptyOp, [], TensorType(i8, taps))] if taps else []
    body = Block(arg_types=[*[i8] * len(window), element])
    b, accumulator = Scalar(body), body.args[-1]
    index = [b.emit(IndexOp, i) for i in range(len(dims))]
    total = accumulator if copied else None
    for access in accesses:
        value, inside = _read(b, block.args[access.operand], access, dims, index)
        if copied:
            total = value if inside is None else b.emit(arith.SelectOp, inside, value, total)
            continue
        if value.type != element:
            value = b.emit(arith.ExtSIOp, value, element)
        if access.weight != 1:
            value = b.emit(arith.MuliOp, value, b.constant(access.weight, element))
        if inside is not None:
            value = b.emit(arith.SelectOp, inside, value, b.constant(0, element))
        total = value if total is None else b.emit(arith.AddiOp, total, value)
    if not copied:
        total = accumulator if total is None else b.emit(arith.AddiOp, accumulator, total)
    body.add_op(YieldOp(total))
    axes = [AffineExpr.dimension(i) for i in range(len(dims))]
    maps = [axes[len(result_shape):]] * len(window) + [axes[:len(result_shape)]]
    result = outer.emit(
        GenericOp, window, [result], Body(body), [AffineMapAttr(AffineMap(len(dims), 0, tuple(m))) for m in maps],
        [IteratorTypeAttr.parallel()] * len(result_shape) + [IteratorTypeAttr.reduction()] * len(taps), [result.type])
    if scale is not None:
        result = _scaled(block, result, scale, _bits(design.numerics, readout["output"]), relu)
    block.add_op(func.ReturnOp(result))
    return block


def _read(b, source, access, dims, index):
    """One input element and whether it exists. The flag is None when every index is inside."""
    inside, position = None, []
    for coefficients, offset, extent in zip(access.matrix, access.offset, _shape(source.type), strict=True):
        ends = [sorted((0, factor * (size - 1))) for factor, size in zip(coefficients, dims, strict=True)]
        at = b.constant(offset, IndexType())
        for factor, axis in zip(coefficients, index):
            if factor:
                at = b.emit(arith.AddiOp, at, b.emit(arith.MuliOp, axis, b.constant(factor, IndexType())))
        if offset + sum(low for low, _ in ends) < 0 or offset + sum(high for _, high in ends) >= extent:
            clamped = b.emit(arith.MinSIOp, b.emit(arith.MaxSIOp, at, b.constant(0, IndexType())),
                             b.constant(extent - 1, IndexType()))
            exists = b.emit(arith.CmpiOp, at, clamped, "eq")
            inside, at = exists if inside is None else b.emit(arith.AndIOp, inside, exists), clamped
        position.append(at)
    return b.emit(tensor.ExtractOp, source, position, source.type.element_type), inside


def _scaled(block, result, scale, bits, relu):
    """Append the declared scaled readout with one binary32 scale, or one per output."""
    gains = arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(
        TensorType(f32, _shape(result.type)), np.broadcast_to(np.asarray(scale, np.float32).ravel(), _size(result.type)).tolist()))
    block.add_op(gains)

    def compute(body):
        b, (value, gain, _) = Scalar(body), body.args
        if relu:
            value = b.emit(arith.MaxSIOp, value, b.constant(0, value.type))
        value = b.emit(xmath.RoundEvenOp, b.emit(arith.MulfOp, b.emit(arith.SIToFPOp, value, f32), gain))
        low, high = (b.emit(arith.ConstantOp, FloatAttr(float(bound), f32)) for bound in signed_bounds(bits))
        value = b.emit(arith.MinimumfOp, b.emit(arith.MaximumfOp, value, low), high)
        body.add_op(YieldOp(b.emit(arith.FPToSIOp, value, IntegerType(bits))))

    identity = AffineMap.identity(len(_shape(result.type)))
    return _tensor_map(block, [result, gains.result], IntegerType(bits), compute, input_maps=[identity, identity])
