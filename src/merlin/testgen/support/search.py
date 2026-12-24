"""Run the registry search: screen every overload, import the legal calls and keep those a mapping admits."""

from __future__ import annotations

import math
import multiprocessing
import os
import time
import traceback
import warnings
from collections import Counter
from dataclasses import replace
from functools import partial
from multiprocessing import connection

import numpy as np

from merlin.common import cpu_pool
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.interface.regions import RegionRefused, decode, matches
from merlin.verification import reference
from merlin.verification.design_reference import region as region_reference

REFUSED_IMPORTS = 4
WITNESSES = 2
PROBED = 8
TIMEOUT_S = 60


def probe_types(design):
    """The narrowest and widest signed integers that a local memory holds, or None without any."""
    formats = design.numerics["formats"]
    held = [formats[m["format"]] for m in design.software["memories"].values()]
    bits = {f["bits"] for f in held if f["kind"] == "signed_integer"}
    return (min(bits), max(bits)) if bits else None


def tile_edge(design):
    return max(m["row_elements"] for m in design.software["memories"].values())


def inputs(call, bits):
    """Full-range values that differ between slots, or the smallest value everywhere."""
    rng = np.random.default_rng(42)
    limit = 1 << (bits - 1)
    if call.lowest:
        return [np.full(s.shape, -limit, f"int{bits}") for s in call.slots() if s.role == "data"]
    return [rng.integers(-limit, limit, size=s.shape, dtype=f"int{bits}") for s in call.slots() if s.role == "data"]


def exact(actual, expected):
    return len(actual) == len(expected) and all(
        a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(actual, expected, strict=True))


def classify_region(design, module):
    """Decode a whole program and name the region rows that admit it, or say why the decoder refused."""
    block = ir.entry_function(module).body.block
    try:
        regions = decode(design, block)
    except RegionRefused as error:
        return None, {"admitted": [], "refusal": error.code}
    counts = np.concatenate([np.bincount(r.linear.row, minlength=r.linear.rows) for r in regions])
    weights = np.concatenate([r.linear.weight for r in regions])
    scales = [r.scale for r in regions if r.scale is not None]
    return regions, {
        "admitted": matches(design, regions, [arg.type for arg in block.args]),
        "exit": "+".join(sorted({r.exit for r in regions})),
        "terms": [int(counts.min()), int(counts.max())],
        "weights": [int(weights.min()), int(weights.max())] if weights.size else [],
        "scales": sorted({float(s) for scale in scales for s in (scale.min(), scale.max())}),
        "relu": any(r.relu for r in regions),
        "inputs": len(block.args),
        "plain": not counts.any() or all(map(_identity, regions)),
    }


def _identity(region):
    """Whether the result holds the elements of one input unchanged and in order."""
    linear, order = region.linear, np.arange(region.linear.rows)
    return bool(np.array_equal(linear.row, order) and np.array_equal(linear.column, order) and not region.relu
                and (linear.operand == linear.operand[:1]).all() and (linear.weight == 1).all()
                and not linear.constant.any() and (region.scale is None or (region.scale == 1).all()))


def _stores(design):
    """Each local memory with its rows, the elements in one, and whether it holds sums."""
    formats = design.numerics["formats"]
    _, wide = probe_types(design)
    for name, memory in design.software["memories"].items():
        bits = formats[memory["format"]]["bits"]
        yield name, memory["bytes"] * 8 // (bits * memory["row_elements"]), memory["row_elements"], bits == wide


def _partial_bits(design):
    """The widths of the running sums that a multiply-accumulate array keeps."""
    formats = design.numerics["formats"]
    return {formats[r["partial_sum"]]["bits"] for r in design.numerics["reductions"].values()}


def _past(design, arrays, results):
    """The hardware limits that this program crosses: a store that one argument or result overfills, and a sum's width."""
    crossed = []
    for name, rows, width, sums in _stores(design):
        for role, held in [("result", results)] if sums else [("input", arrays)]:
            crossed += [f"{name}:{role}{i}" for i, a in enumerate(held)
                        if a.ndim and math.prod(a.shape[:-1]) * math.ceil(a.shape[-1] / width) > rows]
    peak = max((abs(int(e)) for a in results if a.dtype.kind == "i" and a.size for e in (a.min(), a.max())), default=0)
    return crossed + [f"partial_sum:{bits}" for bits in sorted(_partial_bits(design)) if peak >= 1 << (bits - 1)]


def _limit_calls(design, call):
    """Small versions of a probed call that may cross one hardware limit each, by one long axis."""
    from merlin.testgen.support.registry import resized, tile_axes

    narrow, _ = probe_types(design)
    axes = tile_axes(tile_edge(design))
    for bits in _partial_bits(design):
        for axis in axes:
            yield replace(resized(call, {axis: 1 << (bits - 1) - 2 * (narrow - 1)}), lowest=True)
    for _, rows, _, _ in _stores(design):
        for axis in axes:
            yield resized(call, dict.fromkeys(axes, 1) | {axis: rows + 1})


def _classify(design, module, sites, overload):
    """(regions, record) for the mapping that executes this call, else the reason that none does."""
    regions, record = classify_region(design, module)
    if record["admitted"]:
        return regions, {"mapping": record["admitted"][0], **record}
    called = {s["site"] for s in sites if s["overload"] == overload}
    for found in discover(design, module)["regions"]:
        if called.intersection(found["original_sites"]):
            shapes = [arg.type.get_shape() for arg in ir.entry_function(module).body.block.args]
            return None, {"mapping": found["mapping"], "exit": found["exit"], "ranks": [len(s) for s in shapes],
                          "inputs": len(shapes)}
    return None, "region_refused:" + record.get("refusal", "no_row_admits")


def attempt(design, call, narrow, compute, held):
    """Import one call and classify it. Returns a record, or the reason for the first stage that refused it."""
    import torch
    from m2m.api import convert

    from merlin.testgen.support.registry import Program

    arrays = inputs(call, torch.iinfo(narrow).bits)
    args = tuple(torch.from_numpy(a.copy()) for a in arrays)
    stage = "eager"
    try:
        with torch.no_grad():
            model = Program(call, narrow, compute)
            if not all(torch.isfinite(v).all() for v in model.results(*args)):
                return "nonfinite_result"
            result = model(*args)
        results = result if isinstance(result, tuple) else (result,)
        if foreign := {str(v.dtype) for v in results} - {str(t) for t in held}:
            return "result_type:" + "+".join(sorted(foreign))
        eager = [v.numpy() for v in results]
        stage = "export"
        converted = convert(torch.export.export(model, args), args)
        if converted.opaque_calls:
            return "frontend_opaque:" + "+".join(sorted(converted.opaque_calls))
        converted.module.verify()
        stage = "discovery"
        regions, record = _classify(design, converted.module, converted.original_aten_sites, call.overload)
        if isinstance(record, str):
            return record
        stage = "mlir_execution"
        if not exact(reference.evaluate(converted.module, arrays), eager):
            return "mlir_numerical_mismatch"
        if regions is not None and not exact(region_reference(design, regions, arrays), eager):
            return "reference_numerical_mismatch"
        return record | {"past": _past(design, arrays, eager),
                         "written_as": " ".join(sorted({op.name for op in converted.module.walk()}))}
    except Exception as error:
        return f"{stage}_refused:{type(error).__name__}"


def _screen(config, overload):
    from merlin.testgen.support.registry import probe_shapes, screen

    tile, types, results = config
    return screen(overload, probe_shapes(tile), types, results)


def _probe(design, types, item):
    """Try the calls of one overload every way until enough have a mapping or their kind keeps being refused.

    A plain call returns its input unchanged or reads none. Enough means two calls that are not plain and that together
    show two kinds of computation. The most telling call is tried again with each scalar that rounds.
    """
    from merlin.testgen.support.registry import accept, rescaled

    _, calls = item
    narrow, wide, _ = types
    found, reasons, refused, tried = [], Counter(), Counter(), 0
    for call in calls:
        told = [(c, _kind(record)) for c, _, record in found if not record.get("plain")]
        if tried == PROBED or told and all(len(set(column)) >= WITNESSES for column in zip(*told, strict=True)):
            break
        tried += bool(found)
        roles = tuple(slot.role for slot in call.slots())
        for compute in accept(call, types, Counter()):
            if refused[compute, roles] >= REFUSED_IMPORTS:
                continue
            result = attempt(design, call, narrow, compute, (narrow, wide))
            if isinstance(result, str):
                reasons[result] += 1
                refused[compute, roles] += not result.startswith(("eager", "nonfinite", "result_type"))
            else:
                found.append((call, compute, result))
    found.sort(key=lambda witness: (witness[2].get("plain", False), -_kind(witness[2])[-1]))
    for call in rescaled(found[0][0]) if found else ():
        for compute in accept(call, types, Counter()):
            result = attempt(design, call, narrow, compute, (narrow, wide))
            if isinstance(result, str):
                reasons[result] += 1
            else:
                found.append((call, compute, result))
    return found, reasons


def _kind(record):
    """The mapping, its exit, and whether one result element combines several input elements."""
    return record["mapping"], record["exit"], max(record.get("terms", (2,))) > 1


def isolated(function, items, jobs, timeout=TIMEOUT_S):
    """Map in worker processes. An item that kills or stalls its worker yields ``"worker_lost"`` instead of a result."""
    context = multiprocessing.get_context("spawn")
    results, pending, live = [None] * len(items), list(enumerate(items))[::-1], {}

    def feed(worker=None):
        if not pending:
            if worker:
                worker[1].send(None)
                worker[0].join()
            return
        if worker is None:
            ours, theirs = context.Pipe()
            process = context.Process(target=_serve, args=(function, theirs), daemon=True)
            process.start()
            theirs.close()
            worker = process, ours
        index, item = pending.pop()
        worker[1].send((item,))
        live[worker[1]] = worker[0], index, None

    for _ in range(jobs):
        feed()
    while live:
        for pipe in connection.wait(live, timeout=1):
            process, index, _ = live.pop(pipe)
            try:
                state, value = pipe.recv()
            except EOFError:
                process.join()
                results[index] = "worker_lost"
                feed()
            else:
                if state == "started":
                    live[pipe] = process, index, time.monotonic()
                    continue
                if state == "raised":
                    raise RuntimeError(f"{items[index]}: {value}")
                results[index] = value
                feed((process, pipe))
        for pipe, (process, index, since) in list(live.items()):
            if since is not None and time.monotonic() - since > timeout:
                process.kill()
                process.join()
                del live[pipe]
                results[index] = "worker_lost"
                feed()
    return results


def _serve(function, pipe):
    import torch

    os.dup2(os.open(os.devnull, os.O_WRONLY), 2)  # PyTorch prints a native warning for most probed calls.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)  # Fills uninitialized results with NaN.
    warnings.simplefilter("ignore")
    for item, in iter(pipe.recv, None):
        with cpu_pool.slot(label="operator search"):
            pipe.send(("started", None))
            try:
                reply = "done", function(item)
            except Exception:
                reply = "raised", traceback.format_exc()
        pipe.send(reply)


def search(design, overloads=None, *, jobs=None, sites=()):
    """Find witnesses for each overload, by default for the whole registry, and for the calls at workload ``sites``.

    Returns ``{overload: {"witnesses": [(call, compute, record)], "reasons": {reason: count}}}``.
    A search of some overloads can miss arguments that only the gradient of an omitted one supplies.
    """
    import torch

    from merlin.testgen.support.registry import functional_schemas, join_traced, workload_calls

    if overloads is None:
        _, overloads, _ = functional_schemas()
    jobs = jobs or cpu_pool.capacity()
    bits = probe_types(design)
    if bits is None:
        return {}
    narrow, wide = (getattr(torch, f"int{b}") for b in bits)
    types = (narrow, wide, torch.float32)
    screened = isolated(partial(_screen, (tile_edge(design), types, (wide,))), overloads, jobs)
    outcomes = {o: {"witnesses": [], "reasons": Counter({s: 1} if isinstance(s, str) else s.refusals)}
                for o, s in zip(overloads, screened, strict=True)}
    calls = join_traced({o: s for o, s in zip(overloads, screened, strict=True) if not isinstance(s, str)})
    probe = partial(_probe, design, types)
    items = [(o, c) for o, c in calls.items() if c]
    items += [(call.overload, [call]) for call in workload_calls(sites) if call.overload in outcomes]
    retry = []
    for (overload, tried), result in zip(items, isolated(probe, items, jobs), strict=True):
        if isinstance(result, str):
            retry += [(overload, [call]) for call in tried]
        else:
            _merge(outcomes[overload], result)
    for (overload, _), result in zip(retry, isolated(probe, retry, jobs), strict=True):
        _merge(outcomes[overload], ([], Counter({result: 1})) if isinstance(result, str) else result)
    return outcomes


def limit_witnesses(design, found):
    """For each mapping and exit, the ways that the first probed call able to crosses a hardware limit."""
    import torch

    if not found:
        return
    narrow, wide = (getattr(torch, f"int{b}") for b in probe_types(design))
    crossed = set()
    for call, compute, record in found:
        mapped = record["mapping"], record["exit"]
        if mapped in crossed or call.source == "workload":
            continue
        for limited in _limit_calls(design, call):
            result = attempt(design, limited, narrow, compute, (narrow, wide))
            if not isinstance(result, str) and result["past"] and (result["mapping"], result["exit"]) == mapped:
                crossed.add(mapped)
                yield limited, compute, result


def _merge(outcome, result):
    found, reasons = result
    outcome["witnesses"] += found
    outcome["reasons"] += reasons
