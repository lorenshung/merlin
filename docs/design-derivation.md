# Derive compiler artifacts from a design

Merlin uses five authored views. `config.py` selects the build, `isa.py` supplies instruction semantics and encodings, `nums.py` supplies formats and rounding, `sw.py` supplies mappings, storage and synchronization, and `app.py` names workloads and numerical conditions. An elaborated RTL fact can corroborate a declared property such as a memory bank count or instruction decoder. See [design format](design-format.md).

| Artifact | Inputs | Check |
| --- | --- | --- |
| Target dialects and encoding tests | Instruction and tile declarations | Decode, operand constraints, and encoder agreement |
| ATen operator witnesses | PyTorch operator registry and spec numerics | Eager results, imported MLIR results, and eligible device regions |
| Application sections | Captured model graph and live tensors | Source bindings and independent expected outputs |
| Dispatch catalogs | Prepared SSA, spec, and current plan | Region legality, dependency boundaries, and a checked replay |
| RTL facts | Elaborated FIRRTL or CIRCT HW IR | Source-located facts and agreement with available spec declarations |

## Generate an OOT starter and screen ATen

```sh
SPEC=examples/designs/gemmini/spec
OOT=out/scratch/gemmini-compiler

merlin oot new "$OOT" --target gemmini --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed
merlin design support "$SPEC" --out out/scratch/gemmini-operators
```

Run the operator screen in the frontend environment with Merlin, PyTorch and model2MLIR installed. The generated OOT contains the target dialects, encoding tests, input contract, and conversion entry points. Implement the remaining target conversions before compiling complete programs.

## How the operator screen selects a subset

1. Inventory the installed PyTorch ATen overloads. Keep every dispatcher operator that mutates nothing and returns only tensors.
2. Fill the arguments from schema types, defaults and probe shapes that cross the design's tile edge. The PyTorch meta device decides which combinations are legal. Running each accepted call under autograd records the operators that it and its gradient call, with arguments that agree.
3. Try each call on the narrowest signed integers that a local memory holds, widened to the accumulator format, and as a quantized call (binary32 inputs, then a rounded and saturated integer result). With `--bundle`, the calls that the captured workload makes are tried as well. A call that turns each integer into one float also runs with PyTorch's own float result, and between two float tensors. Each matched call is tried once more with every input empty and with one input empty.
4. Execute the call on the CPU, import it through model2MLIR, and decode it. A match needs a declared `region_mappings` row or a matrix mapping. PyTorch, the interpreted MLIR and, for a region, the design reference must return the same bytes. A result may also be `int64`, which PyTorch returns when it adds narrow integers. A sum of accumulator-wide integers has to name a declared result type, because its `int64` result fits no accumulator. A call without an integer CPU kernel is computed in binary64, and is kept only if every value is a whole number below 2^53.
5. Keep a call only if it shows something new: its operator, a kind of computation, a way of writing one, or a hardware limit. Each mapping also gets a call that overfills each local memory and one whose running sum passes the partial-sum width. Number arguments include zero, a negative whole number and 0.1, which have to round, a tiny and a huge number, which make a result zero or saturate it, and a large whole number. For each mapping that can rescale its sums, and for each kind of sum, one program rescales and saturates a sum of the mapping and feeds it to a sum of that kind. Exercise matrix mappings at tile, tail and batched shapes with positive and negative composition obligations. Emit each region row's own programs: every exit, the least and greatest term counts, tile and tail shapes, and a refusal just past each bound.

With `--seed N`, the cases are random calls of the matched overloads instead: other shapes, numbers and input values. The same seed gives the same cases. Use a seed that no compiler author has seen for a final grade.

The report lists every overload with its matching calls or the reason from the furthest stage it reached. Operators are an output of the search. `MERLIN_CPUS` sets the number of worker processes. Source-operator admission records which pieces have device candidates.

## Derive workload coverage

The application declaration selects captures and phases. Merlin traces imported SSA use/def edges, records live-ins and outputs, and groups structurally equivalent sections. Branches, shared values, and repeated occurrences retain their source bindings. Coverage reports count the occurrences and signatures actually exercised. Precision changes need separate qualification.

Use functional cases to check semantics, boundary cases, and expected refusals. Use paired performance runs to compare legal schedules and dispatch covers on the same program, toolchain, and engine. A prepared corpus and an archived study roster may contain different obligations even when their numerical tests overlap. Check those obligations before using one as a replacement.

See [proof capsules](derivation-capsules.md), [dispatch selection](dispatch-selection.md), [the numerical test generators](../src/merlin/testgen/README.md), and [the experiment-prep notebooks](../examples/tutorials/02-experiment-prep.ipynb).
