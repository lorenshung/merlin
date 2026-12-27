"""The out-of-tree repository format: check the layout, probe the compiler and execute its output (``merlin oot``).

The broker serves these actions through :func:`register`: ``check`` is ``merlin oot``'s
own subcommand; ``probe``, ``offload`` and ``run`` are bounded for the agent. All compile under
bubblewrap (hiding the broker's ``--deny`` paths) and draw programs from the
agent's own seed space, so no call reproduces a grader's held-out programs; ``run``
executes at most :data:`MAX_COUNT` small programs, at any fidelity level the design declares below
``fpga-sim`` (``cycle-approx`` gives estimated cycles mid-turn; graded cycles come from
``cycle-accurate``), or on one declared engine by name; ``fpga-sim`` is refused, since the
machine's one FPGA serves final tiers only. Only the design's own declarations are used: the
agent cannot point a run at another ``sims/`` directory. The variables that select held-out
programs or the baseline are removed from their environment (:data:`HIDDEN_ENV`), and
they never read them.

``operators`` is not a sample: it runs the command of the run's own operator gate (``RunConfig.operator_gate``)
on the public derived programs, or on some of them, so its verdict is the gate's. The run binds that command, which
names the programs, so no argument of the agent's reaches another bundle.

``run`` may also go to the background (``wait: false``): the broker queues it as a job on a
snapshot of the repository and returns a job id; ``oot_status`` and ``oot_result`` report on it
(:mod:`merlin.agent.nodes.tools.jobs`). Either way the run takes the shared CPU allowance at the
session's class (``$MERLIN_CPU_PRIORITY``, ``CHECK`` for the agent; :mod:`merlin.agent.nodes.cpu`),
and its outputs go to the session's scratch directory (``$MERLIN_AGENT_SCRATCH``) when there is one.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from merlin.agent.codex.transcript import write_json
from merlin.agent.nodes import cpu
from merlin.agent.nodes.tools.base import Action, Param, ToolSpec, Transport
from merlin.agent.nodes.tools.jobs import MAX_WAIT_S, SCRATCH_ENV
from merlin.common import cpu_pool

MAX_COUNT, MAX_DIM, TIMEOUT_S = 8, 32, 120.0
DETAIL_CHARS = 15_000  # of failure details in one reply, below the broker's cap on output
LONGEST = 40  # programs whose cycles one reply names
PUBLIC_SEED = 0
# Agent seeds draw from [2^30, 2^31); evaluation seeds must lie below 2^30 (RunConfig.validate).
SEED_SPACE = 2**30
HIDDEN_ENV = ("MERLIN_EVAL_SEED", "MERLIN_BASELINE", "MERLIN_BASELINE_RECEIPTS", "MERLIN_FINAL", "MERLIN_ALLOW_FPGA")

TOOLS = (
    ToolSpec(
        name="oot",
        summary="Check the merlin.oot layout of the compiler repository, compile unseen programs through it "
        "and execute what it generates.",
        transport=Transport.BROKER,
        module=__name__,
        actions=(
            Action(
                "oot_check",
                "Check the repository layout, the dialect-level chain and the compiler-not-library rules.",
                ("check",),
                (Param("repo", "path", "repository root (default: the workspace)", positional=True),),
            ),
            Action(
                "oot_probe",
                "Compile freshly drawn programs through every dialect level and report what failed.",
                ("probe",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("count", "int", "number of programs (default 6)"),
                    Param("seed", "int", "fix the random programs, to reproduce a failure"),
                    Param("families", "str", "program families to lower with the candidate's plan, comma-separated"),
                ),
            ),
            Action(
                "oot_offload",
                "Compile freshly drawn programs and run each on Spike with every accelerator command skipped: "
                "reports how many commands forward() issued and how many output elements that need a product are right "
                "without them. "
                "A program that issues none, or whose outputs are mostly right anyway, computed on the host core.",
                ("offload",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", "fix the random programs, to reproduce a failure"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                ),
            ),
            Action(
                "oot_run",
                "Compile a few programs, run the generated code on a simulator and compare every output element "
                "with the reference. Returns each program's result and its harness, log and compile directory. "
                "Pick a fidelity level (the design's first available simulator for it runs; metrics.engine names "
                "it): functional (Spike; its cycles are not timing), cycle-approx (Spike plus a timing model; runs "
                "in milliseconds; its cycles are ESTIMATES, not measurements, with busy cycles per unit and "
                "instruction classes in metrics.profile_by_program) or cycle-accurate (the RTL: exact cycles, slow). "
                "Or name one engine (spike, spike-timing, verilator, gsim). The Spike-based levels execute each "
                "accelerator command at once, so check completion against RTL when qualifying a schedule. "
                "Slow levels (cycle-accurate) can take minutes. Pass wait=false to submit the run as "
                "a background job on a snapshot of the repository as it is now, keep working, and collect it with "
                "oot_result (oot_status shows whether it is queued, with its place in the queue, or running). A few "
                "jobs run at once; more wait their turn. Jobs end with your turn. Pass an out directory inside "
                "the workspace to inspect generated files. Omitting out keeps those files in broker scratch.",
                ("run",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("fidelity", "str", "functional, cycle-approx or cycle-accurate (default functional)"),
                    Param("engine", "str", "one declared engine instead of a level (spike, spike-timing, verilator, "
                          "gsim)"),
                    Param("count", "int", f"number of programs, at most {MAX_COUNT} (default 2)"),
                    Param("seed", "int", f"which programs (default {PUBLIC_SEED}); the same seed draws the same ones"),
                    Param("families", "str", "program families, comma-separated (default: the manifest's)"),
                    Param("max_dim", "int", f"largest m, k or n, at most {MAX_DIM} (default 16)"),
                    Param("isa", "str", "spike --isa, e.g. rv64gcv for vector code"),
                    Param("out", "out", "new workspace directory for harness, compile artifacts and logs, such as .tmp/replay"),
                ),
                background=True,
            ),
            Action(
                "oot_operators",
                "Grade the compiler on the derived operator programs with the grader's own operator check: the same "
                "programs, options and limits, so the verdict is the grader's. Returns every failing case with the "
                "grader's detail. It always runs as a background job on a snapshot of the repository as it is now and "
                "returns a job id: keep working, and collect it with oot_result.",
                ("operators",),
                (
                    Param("repo", "path", "repository root (default: the workspace)", positional=True),
                    Param("cases", "str", "case names, comma-separated; failed: those that failed when they last ran "
                          "here; all: every case", required=True),
                    Param("gate", "path", "the operator check of this run", required=True),
                ),
                background=True,
                detached=True,
                requires_bound=("gate",),
                workspace_repo=True,
            ),
            Action(
                "oot_status",
                "State of background oot jobs: queued (with position in the queue), running, or done; with "
                "how many run at once and how busy the machine is. Without job, every job of this session.",
                (),
                (Param("job", "str", "a job id from oot_run(wait=false) or oot_operators (default: all jobs)"),),
                job="status",
            ),
            Action(
                "oot_result",
                "The result of a background job of oot_run (the same reply it gives when it waits) or oot_operators. "
                "If the job is not done within wait_s seconds, returns its status instead; call again later.",
                (),
                (
                    Param("job", "str", "a job id from oot_run(wait=false) or oot_operators", required=True),
                    Param("wait_s", "int", f"seconds to wait for it to finish, at most {MAX_WAIT_S} (default 60; "
                          "0 only looks)"),
                ),
                job="result",
            ),
        ),
    ),
)


def register(commands) -> None:
    """``merlin oot``'s subcommands, with ``run`` replaced by the agent's bounded version."""
    from merlin.oot import cli

    cli.register(commands)
    commands.choices["probe"].set_defaults(func=_probe, seed=PUBLIC_SEED)
    commands.choices["run"].set_defaults(func=_run, count=2, max_dim=16, seed=PUBLIC_SEED)
    commands.choices["offload"].set_defaults(func=_offload, count=2, max_dim=16, seed=PUBLIC_SEED)
    operators = commands.add_parser("operators")
    operators.add_argument("repo", type=Path)
    operators.add_argument("--cases", required=True)
    operators.add_argument("--gate", type=Path, required=True)
    operators.set_defaults(func=_operators)


def agent_seed(seed: int | None) -> int:
    """Map the agent's seed into [2^30, 2^31), where no evaluation seed lies (config refuses them)."""
    return SEED_SPACE + (PUBLIC_SEED if seed is None else seed) % SEED_SPACE


def _probe(args) -> int:
    from merlin.oot.cli import _probe as probe

    args.seed, args.sandbox = agent_seed(args.seed), True
    with _without(HIDDEN_ENV):
        return probe(args)


def _offload(args) -> int:
    from merlin.oot.cli import _offload as offload

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    args.seed, args.sandbox, args.out = agent_seed(args.seed), True, None
    with _without(HIDDEN_ENV):
        return offload(args)


def _operators(args) -> int:
    """Run the gate's command on the chosen cases; report, and remember beside the command, those that fail."""
    from merlin.oot import cli

    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(required=True))
    gate = parser.parse_args(json.loads(args.gate.read_text()))
    programs = json.loads((gate.bundle / "bundle.json").read_text())["programs"]
    known = [p["name"] for p in programs]
    record = args.gate.with_name("operator-failures.json")

    def failures() -> set[str]:
        return set(json.loads(record.read_text())) if record.is_file() else set()

    named = {"all": set(known), "failed": failures()}.get(args.cases)
    chosen = {name.strip() for name in args.cases.split(",") if name.strip()} if named is None else named
    if unknown := sorted(chosen - set(known)):
        print(f"error: no operator program {', '.join(unknown)}; the names run from {known[0]} to {known[-1]}")
        return 2
    if not chosen:
        print("error: no case failed when it last ran here; name cases, or ask for all")
        return 2
    output = io.StringIO()
    with tempfile.TemporaryDirectory(dir=os.environ.get(SCRATCH_ENV) or None) as out:
        gate.repo, gate.out, gate.verdict, gate.sandbox = [args.repo], Path(out), True, True
        gate.program = None if args.cases == "all" else chosen
        with _without(HIDDEN_ENV), contextlib.redirect_stdout(output):
            if code := gate.func(gate):
                return code
    verdict = json.loads(output.getvalue())
    passed = {c["name"] for c in verdict["checks"] if c["passed"]}
    left = failures() - chosen | chosen - passed
    write_json(record, sorted(left))
    details, others, room = {}, [], DETAIL_CHARS
    for check in verdict["checks"]:
        if check["passed"]:
            continue
        room -= len(check["detail"])
        if room > 0:
            details[check["name"]] = check["detail"]
        else:
            others.append(check["name"])
    slow = {p["name"] for p in programs if p.get("slow")}  # No hardware check runs these.
    cycles = verdict.get("metrics", {}).get("cycles_by_program", {})
    longest = dict(sorted(((n, c) for n, c in cycles.items() if n not in slow), key=lambda item: -item[1])[:LONGEST])
    print(json.dumps({"passed": verdict["passed"], "summary": verdict["summary"], "failing": details,
                      "failing_without_detail": ",".join(others), "failed_when_last_run": len(left),
                      "most_cycles": longest}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1


@contextlib.contextmanager
def _without(names: tuple[str, ...]):
    saved = {n: os.environ.pop(n) for n in names if n in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _run(args) -> int:
    from merlin.oot.cli import _families, _repo, _simulator
    from merlin.oot.grading import run as execution

    if not 1 <= args.count <= MAX_COUNT or not 1 <= args.max_dim <= MAX_DIM:
        print(f"error: count must be 1..{MAX_COUNT} and max_dim 1..{MAX_DIM}")
        return 2
    args.sims = args.design = None  # only the design's own declarations: a sims/ file names what gets executed
    if _fpga(args, _repo(args)):
        print(f"error: {args.engine or args.fidelity} runs on the machine's single FPGA, in final grader tiers only")
        return 2
    out = args.out
    if out is None:
        out = Path(tempfile.mkdtemp(prefix="merlin-oot-run-", dir=os.environ.get(SCRATCH_ENV) or None))
    else:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            print(f"error: cannot create output directory: {exc}")
            return 2
    jobs = execution.jobs_for(args.count)
    with _without(HIDDEN_ENV):
        try:
            report = cpu.run_at(
                cpu.priority(cpu_pool.CHECK), execution.run, _repo(args), cpus=jobs, label=f"oot_run {out.name}",
                count=args.count, seed=agent_seed(args.seed), families=_families(args), sandbox=True, out=out,
                timeout_s=TIMEOUT_S, max_dim=args.max_dim, isa=args.isa, jobs=jobs, **_simulator(args),
            )  # fmt: skip
        except (execution.ToolsMissing, RuntimeError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
    verdict = execution.verdict(report)
    programs = []
    for r in report.results:
        dest = out / r.program
        files = {"harness": dest / "harness.c", "log": dest / f"{report.engine}.log", "compile": dest / "compile"}
        programs.append(
            {"program": r.program, "family": r.family, "shape": r.shape, "passed": r.passed, "detail": r.detail,
             "cycles": r.cycles, **{k: str(p) for k, p in files.items() if p.exists()}}
        )  # fmt: skip
    summary = (f"{verdict['counts']['passed']}/{len(report.results)} programs correct on {report.engine} "
               f"(seed {args.seed}){execution.unmeasured(verdict['checks'])}")  # fmt: skip
    if verdict["metrics"]["fidelity"] == "cycle-approx":
        summary += "; cycles are cycle-approx estimates, not measurements"
    print(json.dumps({"passed": verdict["passed"], "summary": summary, "build_error": report.build_error,
                      "counts": verdict["counts"], "not_measured": verdict["not_measured"],
                      "metrics": verdict["metrics"], "out": str(out), "programs": programs}, indent=1))  # fmt: skip
    return 0 if verdict["passed"] else 1


def _fpga(args, repo: Path) -> bool:
    """Whether the run asks for the FPGA: the ``fpga-sim`` level, or an engine declared at that level."""
    if args.fidelity == "fpga-sim":
        return True
    if not args.engine:
        return False
    from merlin.oot.engines import ToolsMissing, declarations
    from merlin.oot.repository.manifest import load

    try:
        return declarations.option(declarations.sims_dir(load(repo).target), args.engine).fidelity == "fpga-sim"
    except (ToolsMissing, ValueError, OSError):
        return False  # not declared: the run itself says so
