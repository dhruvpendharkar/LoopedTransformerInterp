"""Manual, scheduler-free launch; exactly the configured GPU IDs, no reservations."""

from __future__ import annotations

import csv
import os
import signal
import socket
import subprocess
import sys
import time

from .io import freeze, write_json
from .study import completed_rows, summarize


def gpu_plan(ids, per_worker):
    selected = [x.strip() for x in ids.split(",")]
    if (
        per_worker < 2
        or len(selected) < per_worker
        or len(selected) % per_worker
        or len(set(selected)) != len(selected)
        or any(not x.isdigit() for x in selected)
    ):
        raise ValueError("Choose distinct GPU IDs and complete groups of at least two GPUs")
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    occupied = {
        r[0].strip()
        for r in csv.reader(apps.stdout.splitlines())
        if len(r) == 2 and r[1].strip().isdigit()
    }
    inventory = {
        r[0].strip(): [x.strip() for x in r]
        for r in csv.reader(result.stdout.splitlines())
        if len(r) == 5
    }
    for index in selected:
        r = inventory.get(index)
        if not r or r[1] in occupied or int(r[2]) < 46000 or int(r[3]) >= 1024 or int(r[4]) > 10:
            raise RuntimeError(f"GPU {index} is missing, occupied, unhealthy or too small")
    return dict(
        node=socket.gethostname(),
        groups=[selected[i : i + per_worker] for i in range(0, len(selected), per_worker)],
        gpu_uuids={x: inventory[x][1] for x in selected},
    )


def launch(args, manifest):
    plan = gpu_plan(args.gpu_ids, args.gpus_per_worker)
    if len(plan["groups"]) > len(manifest["tasks"]):
        raise ValueError("More replicas than base tasks; select fewer GPUs or add tasks")
    freeze(args.output / "node_plan.json", plan)
    children = []
    handles = []
    previous = {}

    def stop(signum, frame):
        write_json(args.output / "run_status.json", dict(status="interrupted", signal=signum))
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous[signum] = signal.signal(signum, stop)
    try:
        (args.output / "logs").mkdir(exist_ok=True)
        for rank, group in enumerate(plan["groups"]):
            handle = (args.output / "logs" / f"rank-{rank:05d}.log").open("a")
            handles.append(handle)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(group),
                OMP_NUM_THREADS=str(args.cpu_threads),
                MKL_NUM_THREADS=str(args.cpu_threads),
            )
            command = [
                sys.executable,
                "-m",
                "inkling_eval.cli",
                "run",
                "--policy",
                "inkling",
                "--config",
                str(args.config),
                "--output",
                str(args.output),
                "--rank",
                str(rank),
                "--world",
                str(len(plan["groups"])),
                "--cpu-threads",
                str(args.cpu_threads),
                "--worker",
            ]
            if split := getattr(args, "split", None):
                command.extend(["--split", split])
            children.append(
                subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            )
            print(f"Started rank {rank} PID {children[-1].pid} GPUs {group}", flush=True)
        write_json(
            args.output / "run_status.json",
            dict(status="running", workers=[p.pid for p in children]),
        )
        last = 0
        while any(p.poll() is None for p in children):
            for rank, p in enumerate(children):
                code = p.poll()
                if code is not None and code != 0:
                    raise RuntimeError(
                        f"Worker rank={rank} PID={p.pid} exited status={code}; read logs/rank-{rank:05d}.log"
                    )
            if time.monotonic() - last > 30:
                print(
                    f"Completed episodes: {len(list((args.output / 'episodes').glob('*/result.json')))} / {len(manifest['episodes'])}",
                    flush=True,
                )
                last = time.monotonic()
            time.sleep(0.2)
        if any(p.returncode != 0 for p in children):
            raise RuntimeError("Worker failed at completion; inspect worker logs")
        completed_rows(args.output, manifest, require_complete=True)
        report = summarize(args.output, manifest)
        write_json(
            args.output / "run_status.json",
            dict(status="complete", episodes=report["completed_episodes"]),
        )
    except Exception as error:
        write_json(args.output / "run_status.json", dict(status="failed", error=str(error)))
        raise
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for h in handles:
            h.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
