"""Pack the derived cases into one m2m bundle that an OOT grader can compile and run."""

import shutil

import numpy as np


def _names(module, count):
    function = next(op for op in module.walk() if op.name == "func.func")
    declared = function.arg_attrs or [None] * count
    return [attrs.data["prov.arg_name"].data if attrs and "prov.arg_name" in attrs.data else f"arg{i}"
            for i, attrs in enumerate(declared)]


def write_programs(root, cases):
    """Write ``root/programs`` and give each case the frontend's refusal, or None when the bundle holds it."""
    import torch
    from m2m.api import Argument
    from m2m.bundle import write_manifest, write_program
    from m2m.inspect import census
    from m2m.ir.text import parse_module

    from merlin.compiler.frontend.bundle import open_bundle
    from merlin.compiler.frontend.prepare import FrontendRefusal, prepare_program

    out, programs = root / "programs", {}

    def publish():
        write_manifest(out, {"format": "as_authored", "workload": {"name": "derived_operators"}, "bindings": [],
                             "programs": list(programs.values())})

    stored = {row["directory"].rpartition("/")[2].replace("-", "_"): row for row in cases if "directory" in row}
    for name, row in stored.items():
        folder = root / row["directory"]
        text = (folder / "program.mlir").read_text()
        module = parse_module(text)
        with np.load(folder / "tensors.npz") as tensors:
            arguments = [Argument(i, key, "input", None, torch.from_numpy(tensors[f"arg{i}"]))
                         for i, key in enumerate(_names(module, row["arguments"]))]
            outputs = [tensors[f"out{i}"] for i in range(row["outputs"])]
        entry = write_program(out / name, mlir_text=text, arguments=arguments, outputs=outputs)
        programs[name] = {"name": name, "dir": name, "census": census(module), **entry}
    if not programs:
        return
    publish()
    bundle = open_bundle(out)
    for program in bundle.programs:
        stored[program.name]["frontend_refusal"] = None
        try:
            prepare_program(program, bundle.format)
        except FrontendRefusal as error:
            stored[program.name]["frontend_refusal"] = str(error)
            del programs[program.name]
            shutil.rmtree(out / program.name)
    publish()
