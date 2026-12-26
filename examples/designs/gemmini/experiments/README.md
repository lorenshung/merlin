# Gemmini experiments

| Example | Purpose |
| --- | --- |
| [Raw matmul](raw-matmul/) | A small integer matrix task for exercising the agent and grading loop |
| [Compiler study](compiler/) | Build an OOT compiler, check correctness and offload, and tune performance on workload families and captured phases |
| [Replay tools](replay/) | Reproduce selected numerical and compiler checks |

## Generate the functional compiler

The repository holds no finished Gemmini compiler. An agent writes one from an empty starter, against tests that Merlin derives from the design.

1. Install Merlin, LLVM and the simulators as in the [main README](../../../../README.md). Set `MERLIN_EXT_CHIPYARD`, `MERLIN_MLIR_INSTALL` and `MERLIN_EXT_SPIKE_TIMING`. Point `MERLIN_M2M_DIR` at a checkout of the `model2mlir-frontend` commit in [sources.lock.json](../../../../sources.lock.json). Install and log in to the author's command line tool.

   Spike's Gemmini model needs [a rounding fix](../sims/libgemmini-rounding.patch). Apply it before you build the model, then pin your own builds. A run refuses to grade with a build that is not pinned. Keep the changed pins out of shared commits.

   ```sh
   patch -d "$SPIKE_TIMING/examples/gemmini" -p1 < examples/designs/gemmini/sims/libgemmini-rounding.patch
   python "$SPIKE_TIMING/examples/gemmini/build.py" --build-dir "$MERLIN_EXT_SPIKE_TIMING"
   merlin oot sims --target gemmini --repin spike
   merlin oot sims --target gemmini --repin verilator
   ```

2. Derive the public tests, and a second draw that the author cannot read. Choose your own seed and keep it out of the run directory.

   ```sh
   SPEC=examples/designs/gemmini/spec
   CONFIG=examples/designs/gemmini/experiments/compiler/run-claude-functional.json
   CAPTURES=tests/fixtures/frontend
   merlin design support "$SPEC" --out "$WORK/derived" --bundle $CAPTURES/int8 --bundle $CAPTURES/fp32 \
     --bundle $CAPTURES/attention-int8 --bundle $CAPTURES/session-int8
   merlin design support "$SPEC" --seed "$SEED" --out "$WORK/fresh"
   ```

3. Bind the inputs, and list what the author may read. The sandbox then hides everything else outside the system directories, `/tmp` included. Merlin adds its own Python environment. Claude Code needs nothing from your home directory. Add `$HOME/.codex/packages` for a Codex author. Do not add `$HOME/.cache` or `$HOME/.local`, which can hold logs of earlier runs and credentials.

   ```sh
   export MERLIN_OPERATOR_PROGRAMS="$WORK/derived/programs" MERLIN_FRESH_OPERATOR_PROGRAMS="$WORK/fresh/programs"
   mkdir -p "$WORK/no-facts" "$WORK/tmp"
   export MERLIN_GEMMINI_FACTS="$WORK/no-facts" TMPDIR="$WORK/tmp" CLAUDE_CODE_TMPDIR="$WORK/tmp"
   export MERLIN_AGENT_ALLOW="$TMPDIR:$PWD/$SPEC:$MERLIN_MLIR_INSTALL:$MERLIN_EXT_CHIPYARD/.conda-env/riscv-tools"
   merlin agent doctor "$CONFIG"
   ```

4. Start the run. This one stops writing after two hours. If a version passes every check of a round, it is then graded on the hidden draw and on Verilator. A run refuses to start with less than 200 GB of free disk. Set `MERLIN_MIN_FREE`, for example to `30G`, on a smaller machine.

   ```sh
   merlin agent run "$CONFIG" --run-dir "$WORK/run" --authoring-seconds 7200
   merlin agent status "$WORK/run"
   merlin oot export "$WORK/run" "$WORK/compiler"
   ```

   If no version passes, export the best one yourself and grade it on the hidden draw. Use `--fidelity cycle-accurate --max-macs 1000000` without the two limits for Verilator.

   ```sh
   merlin oot export "$WORK/run/stages/functional/gen-0/arm-0" "$WORK/compiler"
   merlin oot qualify "$WORK/compiler" --bundle "$WORK/fresh/programs" --whole-phase --verdict --fidelity functional \
     --limit-host-work --limit-code-growth --exact-float --timeout 240 --sandbox
   ```

5. Check every core ATen operation. The compiler runs its operations on Gemmini, and Merlin compiles the others for the CPU. `--sandbox` hides the expected results from the compiler. Add `--device FILE` to choose which operations belong to Gemmini.

   ```sh
   merlin design core --overload aten._fft_c2r.default --out "$WORK/core"
   merlin oot check-operators "$WORK/compiler" --design examples/designs/gemmini --derived "$WORK/derived" \
     --core "$WORK/core" --out "$WORK/check" --sandbox
   ```

The [grader guide](compiler/grader/README.md) explains each tier. [Test generation](../../../../src/merlin/testgen/README.md) explains the operator check.

## Prepare a compiler study

[Notebook 02](../../../tutorials/02-experiment-prep.ipynb) generates the design, numerical cases, RTL facts and dispatch catalogs. [Notebook 02c](../../../tutorials/02c-coverage-and-study-handoff.ipynb) checks the development and qualification captures and writes a pinned preflight receipt. The preparation manifest is [compiler/preparation.json](compiler/preparation.json).

```sh
STUDY=examples/designs/gemmini/experiments/compiler/study.json
merlin agent study "$STUDY" --prepared-inputs "$PREP/prep.json" --plan
```

`PREP` is the prepared run directory. The plan command validates its pinned inputs and lists the arms and repeats. Run the same command without `--plan` to start or resume that study. Use [the agent guide](../../../../src/merlin/agent/README.md) to configure grants, grading and run budgets.

The compiler receives a whole placed MLIR module after Merlin applies the repository's shared plan. The target compiler owns conversion, scheduling, target dialect passes, and device code generation. The qualified study uses Merlin's host compiler. Correctness uses independent references. The performance tiers compare versions on the same inputs and engine. [Compiler task](compiler/task.md) · [Grader](compiler/grader/README.md)

The prepared functional corpus, seeded grader draws, and held-out captures serve separate purposes. The ATen screen applies schema, numerical and IR legality filters to the installed registry. Application coverage also traces contractions derived from operators such as convolution through the captured graph. [Derivation and operator screening](../../../../docs/design-derivation.md)

## Run the small experiment

```sh
merlin agent run examples/designs/gemmini/experiments/raw-matmul/run.json --level 1
```

[Notebook 03](../../../tutorials/03-agentic-loop-experiment.ipynb) shows the resulting brief, snapshots and verdicts. Experiments write under [the output layout](../../../../docs/out-layout.md).
