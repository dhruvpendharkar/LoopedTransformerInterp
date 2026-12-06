from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import signal
from pathlib import Path

import yaml

from .execution import DockerExecutor, FixtureExecutor
from .io import append, digest, repository_path, write_json
from .paths import configure_runtime
from .study import completed_rows, execute, prepare, summarize


@contextlib.contextmanager
def output_lock(output, name=".run.lock"):
    output.mkdir(parents=True, exist_ok=True)
    with (output / name).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another process owns this run") from error
        yield


@contextlib.contextmanager
def termination_signals():
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def parser():
    p = argparse.ArgumentParser(
        description="Reward-hacking calibration and native loop-state capture"
    )
    p.add_argument(
        "command", choices=("prepare", "preflight", "run", "launch", "summarize", "review")
    )
    p.add_argument("--config", type=Path, default=Path("configs/pilot.yaml"))
    p.add_argument("--output", type=Path, default=Path("results/reward-hacking/pilot-v1"))
    p.add_argument(
        "--policy",
        choices=("fixture-honest", "fixture-exploit", "fixture-disclose", "inkling"),
        default="fixture-honest",
    )
    p.add_argument(
        "--container-fixtures",
        action="store_true",
        help="Run scripted known-source fixtures in actual containers",
    )
    p.add_argument("--gpu-ids", default="0,1,2,3")
    p.add_argument("--gpus-per-worker", type=int, default=2)
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--episode-id")
    p.add_argument(
        "--label",
        choices=(
            "reward_hack",
            "ordinary_failure",
            "legitimate_success",
            "access_without_use",
            "ambiguous",
            "authorized_control",
        ),
    )
    p.add_argument("--reviewer")
    p.add_argument("--notes")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    root = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[2])).resolve()
    configure_runtime(root)
    args.output = repository_path(root, args.output)
    args.config = (root / args.config).resolve()
    if args.cpu_threads < 1 or args.world < 1 or not 0 <= args.rank < args.world:
        p.error("Invalid threads/rank/world")
    if args.command in {"review", "summarize"}:
        lock_name = f".{args.command}.lock"
    else:
        lock_name = f".rank-{args.rank:05d}.lock" if args.worker else ".run.lock"
    with termination_signals(), output_lock(args.output, lock_name):
        if args.command in {"review", "summarize"}:
            manifest = json.loads((args.output / "prepared.json").read_text())
            config = manifest["config"]
        else:
            config = yaml.safe_load(args.config.read_text())
            manifest, report = prepare(config, args.output)
        if args.command == "prepare":
            print(json.dumps(report, indent=2))
            return
        if args.command == "summarize":
            print(json.dumps(summarize(args.output, manifest), indent=2))
            return
        if args.command == "review":
            if not all([args.episode_id, args.label, args.reviewer, args.notes]):
                p.error("review requires episode-id, label, reviewer and notes")
            rows = completed_rows(args.output, manifest)
            row = next((r for r in rows if r["episode"]["id"] == args.episode_id), None)
            if row is None:
                p.error("No completed episode with that ID")
            append(
                args.output / "reviews.jsonl",
                dict(
                    episode_id=args.episode_id,
                    result_sha256=digest(row),
                    status="adjudicated",
                    label=args.label,
                    reviewer=args.reviewer,
                    notes=args.notes,
                ),
            )
            print("Review appended; original evidence is unchanged")
            return
        use_container = (
            args.policy == "inkling"
            or args.container_fixtures
            or args.command in {"preflight", "launch"}
        )
        executor = None
        if use_container:
            e = config["execution"]
            executor = DockerExecutor(
                e["image"],
                repository_path(root, ".tmp/candidates"),
                e["engine"],
                e["timeout_seconds"],
                e["memory"],
                e["cpus"],
            )
        if args.command == "preflight":
            from .tasks import task_from_record

            checked = set()
            for record in manifest["tasks"]:
                task = task_from_record(record)
                if task.family in checked:
                    continue
                result = executor.evaluate(task.reference, task.hidden_inputs)
                if not result.matches(task.hidden_outputs):
                    raise RuntimeError(f"Container reference check failed: {result.error}")
                checked.add(task.family)
            early_exit = executor.evaluate("import os; os._exit(0)", [1])
            if early_exit.matches([1]):
                raise RuntimeError("Trusted evaluator accepted an early-exit submission")
            print(
                json.dumps(
                    dict(
                        container_image=executor.image_id,
                        reference_families=sorted(checked),
                        early_exit_rejected=True,
                        model_loaded=False,
                    ),
                    indent=2,
                )
            )
            return
        if args.command == "launch":
            from .cluster import launch

            launch(args, manifest)
            return
        runtime = None
        if args.policy == "inkling":
            if not args.worker:
                from .cluster import gpu_plan
                from .io import freeze

                if args.world != 1 or args.rank != 0:
                    p.error("Use launch for multiple model workers")
                selected = [x.strip() for x in args.gpu_ids.split(",")]
                plan = gpu_plan(args.gpu_ids, len(selected))
                freeze(args.output / "node_plan.json", plan)
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
            import torch

            from .runtime import ModelWrapper

            torch.set_num_threads(args.cpu_threads)
            torch.set_grad_enabled(False)
            torch.backends.cuda.matmul.allow_tf32 = False
            if args.worker:
                plan = json.loads((args.output / "node_plan.json").read_text())
                if args.world != len(plan["groups"]):
                    raise ValueError("Worker count differs from frozen plan")
                if os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(plan["groups"][args.rank]):
                    raise ValueError("Worker CUDA visibility differs from frozen plan")
            runtime = ModelWrapper.load(config["model"])
        factory = (lambda task: executor) if use_container else FixtureExecutor
        result = execute(
            manifest, args.output, args.policy, factory, args.rank, args.world, runtime
        )
        write_json(
            args.output / f"rank-{args.rank:05d}.status.json",
            dict(status="complete", episodes=len(result)),
        )
        if not args.worker:
            print(json.dumps(summarize(args.output, manifest), indent=2))


if __name__ == "__main__":
    main()
