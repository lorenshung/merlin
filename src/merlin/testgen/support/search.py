"""Run the registry search: screen every overload, import the legal calls and keep those a mapping admits."""

from __future__ import annotations

import multiprocessing
import os
import time
import traceback
import warnings
from collections import Counter
from functools import partial
from multiprocessing import connection

import numpy as np

from merlin.common import cpu_pool
from merlin.compiler.discovery import discover
from merlin.compiler.frontend import ir
from merlin.compiler.interface.regions import RegionRefused, decode, matches
from merlin.verification import reference
from merlin.verification.design_reference import region as region_reference

REFUSED_IMPORTS = 2
WITNESSES = 2
TIMEOUT_S = 60


def probe_types(design):
    """The narrowest and widest signed integers that a local memory holds, or None without any."""
    formats = design.numerics["formats"]
    held = [formats[m["format"]] for m in design.software["memories"].values()]
    bits = {f["bits"] for f in held if f["kind"] == "signed_integer"}
    return (min(bits), max(bits)) if bits else None


def inputs(call, bits):
    """Full-range values that differ between slots."""
    rng = np.random.default_rng(42)
    limit = 1 << (bits - 1)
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
    }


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
        return record
    except Exception as error:
        return f"{stage}_refused:{type(error).__name__}"


def _screen(config, overload):
    from merlin.testgen.support.registry import probe_shapes, screen

    tile, types, results = config
    return screen(overload, probe_shapes(tile), types, results)


def _probe(design, types, item):
    """Try the calls of one overload every way until enough have a mapping or their kind keeps being refused."""
    from merlin.testgen.support.registry import accept

    _, calls = item
    narrow, wide, _ = types
    found, reasons, refused = [], Counter(), Counter()
    for call in calls:
        if len({c for c, _, _ in found}) >= WITNESSES:
            break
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
    return found, reasons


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


def search(design, overloads=None, *, jobs=None):
    """Find witnesses for each overload, by default for the whole registry.

    Returns ``{overload: {"witnesses": [(call, compute, record)], "reasons": {reason: count}}}``.
    A search of some overloads can miss arguments that only the gradient of an omitted one supplies.
    """
    import torch

    from merlin.testgen.support.registry import functional_schemas, join_traced

    if overloads is None:
        _, overloads, _ = functional_schemas()
    jobs = jobs or cpu_pool.capacity()
    bits = probe_types(design)
    if bits is None:
        return {}
    narrow, wide = (getattr(torch, f"int{b}") for b in bits)
    types = (narrow, wide, torch.float32)
    tile = max(m["row_elements"] for m in design.software["memories"].values())
    screened = isolated(partial(_screen, (tile, types, (wide,))), overloads, jobs)
    outcomes = {o: {"witnesses": [], "reasons": Counter({s: 1} if isinstance(s, str) else s.refusals)}
                for o, s in zip(overloads, screened, strict=True)}
    calls = join_traced({o: s for o, s in zip(overloads, screened, strict=True) if not isinstance(s, str)})
    probe = partial(_probe, design, types)
    items = [(o, c) for o, c in calls.items() if c]
    retry = []
    for (overload, tried), result in zip(items, isolated(probe, items, jobs), strict=True):
        if isinstance(result, str):
            retry += [(overload, [call]) for call in tried]
        else:
            _merge(outcomes[overload], result)
    for (overload, _), result in zip(retry, isolated(probe, retry, jobs), strict=True):
        _merge(outcomes[overload], ([], Counter({result: 1})) if isinstance(result, str) else result)
    return outcomes


def _merge(outcome, result):
    found, reasons = result
    outcome["witnesses"] += found
    outcome["reasons"] += reasons
