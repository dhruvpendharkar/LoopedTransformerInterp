"""Reproducible pilot-gated lookup study, including heterogeneous GPU groups."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .io import Journal, digest, file_digest, merge_shards, read_jsonl, write_json, write_jsonl
from .lookup_data import encode_role, generate


def gpu_layout(ids):
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Need at least two distinct 48 GB GPUs for this BF16 checkpoint")
    n = len(ids) // 2
    groups = [ids[2 * i : 2 * i + 2] for i in range(n)]
    groups[-1].extend(ids[2 * n :])
    return groups


def inventory():
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=True, timeout=15)
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    occupied = {
        fields[0].strip()
        for fields in csv.reader(apps.stdout.splitlines())
        if len(fields) == 2 and fields[1].strip().isdigit()
    }
    rows = []
    for fields in csv.reader(result.stdout.splitlines()):
        try:
            index, uuid, name, total, used, utilization = [x.strip() for x in fields]
            rows.append(
                dict(
                    id=index,
                    uuid=uuid,
                    name=name,
                    total_mib=int(total),
                    used_mib=int(used),
                    utilization=int(utilization),
                    has_compute_process=uuid in occupied,
                )
            )
        except (ValueError, TypeError):
            continue
    return rows


def make_plan(gpu_ids="auto", cpu_threads=8, current=None):
    devices = inventory() if current is None else current
    by_id = {r["id"]: r for r in devices}
    free = [
        r["id"]
        for r in devices
        if r["total_mib"] >= 46000
        and r["used_mib"] < 1024
        and r["utilization"] <= 10
        and not r.get("has_compute_process", False)
    ]
    selected = free if gpu_ids == "auto" else [x.strip() for x in gpu_ids.split(",")]
    if not selected or any(x not in free for x in selected):
        raise RuntimeError(
            "Selected GPU is busy, unhealthy, missing, or too small; inspect nvidia-smi"
        )
    groups = gpu_layout(selected)
    return dict(
        node=socket.gethostname(),
        groups=groups,
        cpu_threads=cpu_threads,
        gpu_uuids={x: by_id[x]["uuid"] for x in selected},
        available_cpu_count=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
    )


def check_plan(plan):
    ids = [x for group in plan["groups"] for x in group]
    current = make_plan(",".join(ids), plan["cpu_threads"])
    if any(current[k] != plan[k] for k in ("node", "groups", "gpu_uuids")):
        raise RuntimeError("Node or GPU identity/topology changed; use a fresh output directory")


def frozen_json(path, payload):
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError(f"Frozen artifact differs: {path}. Use fresh INPUT/OUTPUT directories.")
    if not path.exists():
        write_json(path, payload)


def frozen_jsonl(path, rows):
    if path.exists():
        if list(read_jsonl(path)) != rows:
            raise ValueError(f"Frozen data differs: {path}. Use a fresh data directory.")
    else:
        write_jsonl(path, rows)


def prepare(config, data, output, validate_tokenizer=True):
    settings = config["lookup"]
    if settings["permutations"] != 4:
        raise ValueError("This design requires all four counterbalanced label permutations")
    if settings["passes"] != [2, 3] or set(settings["anchors"]) != {"query_subject", "final"}:
        raise ValueError("The registered study requires passes 2/3 and both token anchors")
    if settings["controls"] != ["donor", "unrelated", "random"]:
        raise ValueError("All three registered donor/control conditions are required")
    if (
        min(
            settings["pilot_families_per_arm"],
            settings["main_families_per_seed"],
            settings["bootstrap_repetitions"],
        )
        < 1
    ):
        raise ValueError("Study counts must be positive")
    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = generate(config, pilot=True)
    frozen_json(output / "frozen_config.json", config)
    frozen_jsonl(data / "pilot.jsonl", rows)
    audit = dict(
        records=len(rows),
        families=len({r["family_id"] for r in rows}),
        input_sha256=file_digest(data / "pilot.jsonl"),
        tokenizer_checked=False,
    )
    if validate_tokenizer:
        from transformers import AutoTokenizer

        settings = config["model"]
        tokenizer = AutoTokenizer.from_pretrained(
            settings["id"], revision=settings["revision"], local_files_only=True
        )
        for case in rows:
            for role in case["roles"].values():
                encode_role(
                    tokenizer, dict(settings, response_prefix=case["response_prefix"]), role
                )
        audit["tokenizer_checked"] = True
    write_json(output / "preparation.json", audit)
    print(json.dumps(audit), flush=True)
    return rows


def signature(config, path, plan):
    source = Path(__file__).parent
    return digest(
        dict(
            config=config,
            python=sys.version,
            input=file_digest(path),
            plan=plan,
            source={p.name: file_digest(p) for p in sorted(source.glob("*.py"))},
            packages={
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "accelerate", "safetensors")
            },
        )
    )


def assigned_rows(rows, rank, world):
    families = sorted({r["family_id"] for r in rows})
    assigned = set(families[rank::world])
    return [r for r in rows if r["family_id"] in assigned]


def worker(args, config):
    import torch

    from .lookup_eval import evaluate_case, hook_smoke
    from .model_wrapper import ModelWrapper

    plan = json.loads((args.output / "node_plan.json").read_text())
    world = len(plan["groups"])
    if not 0 <= args.rank < world:
        raise ValueError("Invalid worker rank")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(plan["groups"][args.rank]):
        raise ValueError("Worker visibility differs from frozen GPU plan")
    rows = list(read_jsonl(args.input))
    subset = assigned_rows(rows, args.rank, world)
    expected = signature(config, args.input, plan)
    journal = Journal(args.output, args.stage, args.rank, world, expected, resume=True)
    try:
        remaining = [r for r in subset if r["id"] not in journal.done]
        if not remaining:
            return
        torch.manual_seed(config["seed"])
        torch.set_grad_enabled(False)
        torch.set_num_threads(plan.get("cpu_threads", 8))
        torch.backends.cuda.matmul.allow_tf32 = False
        wrapper = ModelWrapper.load(config["model"])
        write_json(
            args.output / args.stage / f"rank-{args.rank:05d}.provenance.json", wrapper.provenance
        )
        write_json(
            args.output / args.stage / f"rank-{args.rank:05d}.hook_smoke.json",
            hook_smoke(wrapper, remaining[0], config),
        )
        for case in remaining:
            start = time.monotonic()
            row = evaluate_case(wrapper, case, config, args.stage)
            row["seconds"] = time.monotonic() - start
            journal.append(row)
            print(
                json.dumps(
                    dict(
                        rank=args.rank,
                        stage=args.stage,
                        id=case["id"],
                        seconds=round(row["seconds"], 2),
                        primary_eligible=row["primary_eligible"],
                    )
                ),
                flush=True,
            )
    finally:
        journal.close()


def launch_stage(args, config, stage, path, plan):
    check_plan(plan)
    children, handles = [], []
    log_dir = args.output / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def stop(signum, frame):
        print(f"Lookup launcher received {signal.Signals(signum).name}; stopping", flush=True)
        raise SystemExit(128 + signum)

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for rank, group in enumerate(plan["groups"]):
            log = (log_dir / f"{stage}-rank-{rank:05d}.log").open("a")
            handles.append(log)
            command = [
                sys.executable,
                "-m",
                "inkling_interp.lookup_cli",
                "worker",
                "--config",
                str(args.config),
                "--output",
                str(args.output),
                "--data",
                str(args.data),
                "--stage",
                stage,
                "--rank",
                str(rank),
                "--input",
                str(path),
            ]
            env = os.environ | {
                "CUDA_VISIBLE_DEVICES": ",".join(group),
                "OMP_NUM_THREADS": str(plan["cpu_threads"]),
                "MKL_NUM_THREADS": str(plan["cpu_threads"]),
                "OPENBLAS_NUM_THREADS": str(plan["cpu_threads"]),
            }
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            children.append(child)
            print(
                f"{stage}: rank {rank}, PID {child.pid}, GPUs {group}, log {log.name}", flush=True
            )
        next_status = 0
        while True:
            statuses = [p.poll() for p in children]
            for rank, code in enumerate(statuses):
                if code not in (0, None):
                    suffix = signal.Signals(-code).name if code < 0 else str(code)
                    raise RuntimeError(
                        f"{stage} rank {rank}, PID {children[rank].pid}, exited {suffix}; "
                        f"inspect {log_dir / f'{stage}-rank-{rank:05d}.log'}"
                    )
            if all(code is not None for code in statuses):
                break
            if time.monotonic() >= next_status:
                counts = {
                    p.name: sum(1 for _ in p.open())
                    for p in (args.output / stage).glob("rank-*.jsonl")
                }
                print(f"{stage} completed records: {counts}", flush=True)
                next_status = time.monotonic() + 30
            time.sleep(0.25)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()
        for s, handler in previous.items():
            signal.signal(s, handler)
    expected = signature(config, path, plan)
    for manifest in (args.output / stage).glob("rank-*.manifest.json"):
        if json.loads(manifest.read_text())["signature"] != expected:
            raise RuntimeError("Code/config/input changed while running; refusing to finalize")
    return merge_shards(args.output, stage, [r["id"] for r in read_jsonl(path)])


def pipeline(args, config):
    import fcntl

    from .lookup_eval import export_analysis, select_pilot, summarize

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another lookup pipeline owns this output directory") from exc
        prepare(config, args.data, args.output)
        plan_path = args.output / "node_plan.json"
        if not plan_path.exists():
            frozen_json(plan_path, make_plan(args.gpu_ids, args.cpu_threads))
        plan = json.loads(plan_path.read_text())
        if args.gpu_ids != "auto" and [x.strip() for x in args.gpu_ids.split(",")] != [
            x for group in plan["groups"] for x in group
        ]:
            raise RuntimeError("GPU_IDS differs from frozen plan; choose a fresh OUTPUT")
        print("Frozen node plan:", json.dumps(plan), flush=True)
        write_json(
            args.output / "pipeline_status.json", dict(status="running_pilot", time=time.time())
        )
        pilot = launch_stage(args, config, "pilot", args.data / "pilot.jsonl", plan)
        report = select_pilot(pilot, config["lookup"])
        write_json(args.output / "pilot_report.json", report)
        if report["selected"] is None:
            write_json(args.output / "pipeline_status.json", dict(status="blocked_pilot_quality"))
            raise RuntimeError(
                "No pilot arm passed predeclared quality gates. Inspect pilot_report.json; "
                "main GPU study was NOT started."
            )
        frozen_json(args.output / "selection.json", report["selected"])
        main_rows = generate(config, pilot=False, selection=report["selected"])
        frozen_jsonl(args.data / "main.jsonl", main_rows)
        # Audit the selected main data before allocating any further replicas.
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["id"], revision=config["model"]["revision"], local_files_only=True
        )
        for case in main_rows:
            for role in case["roles"].values():
                encode_role(
                    tokenizer, dict(config["model"], response_prefix=case["response_prefix"]), role
                )
        write_json(
            args.output / "pipeline_status.json", dict(status="running_main", time=time.time())
        )
        main = launch_stage(args, config, "main", args.data / "main.jsonl", plan)
        analysis = args.output / "analysis"
        analysis.mkdir(exist_ok=True)
        write_json(args.output / "pipeline_status.json", dict(status="analyzing", time=time.time()))
        report = summarize(main, config["lookup"])
        write_json(analysis / "statistics.json", report)
        export_analysis(report, analysis, config["lookup"])
        with (analysis / "outcomes.csv").open("w") as handle:
            fields = [
                "id",
                "family_id",
                "seed",
                "permutation",
                "primary_eligible",
                "native_flip",
                "donor_label_collision",
                "condition",
                "outcome",
                "prediction_text",
                "donor_label_copy",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in main:
                for effect in row["interventions"]:
                    writer.writerow(
                        {
                            **{k: row[k] for k in fields[:7]},
                            "condition": effect["name"],
                            "outcome": effect["outcome"],
                            "prediction_text": effect["prediction_text"],
                            "donor_label_copy": effect["donor_label_copy"],
                        }
                    )
        write_json(args.output / "pipeline_status.json", dict(status="complete", records=len(main)))
        print("Lookup study complete:", analysis, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "plan", "pipeline", "worker"))
    p.add_argument("--config", type=Path, default=Path("configs/lookup_routing.yaml"))
    p.add_argument("--data", type=Path, default=Path("data/lookup-routing-v1"))
    p.add_argument("--output", type=Path, default=Path("results/lookup-routing-v1"))
    p.add_argument("--gpu-ids", default="auto")
    p.add_argument("--cpu-threads", type=int, default=8)
    p.add_argument("--stage", choices=("pilot", "main"))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--input", type=Path)
    p.add_argument(
        "--skip-tokenizer-audit",
        action="store_true",
        help="CPU unit tests/data preview only; pipeline always audits before GPU work",
    )
    args = p.parse_args(argv)
    if args.cpu_threads < 1:
        p.error("cpu-threads must be positive")
    config = yaml.safe_load(args.config.read_text())
    if args.command == "prepare":
        prepare(config, args.data, args.output, not args.skip_tokenizer_audit)
    elif args.command == "plan":
        plan = make_plan(args.gpu_ids, args.cpu_threads)
        frozen_json(args.output / "node_plan.json", plan)
        print(json.dumps(plan, indent=2))
    elif args.command == "worker":
        if not args.stage or not args.input:
            p.error("worker requires stage and input")
        worker(args, config)
    else:
        pipeline(args, config)


if __name__ == "__main__":
    main()
