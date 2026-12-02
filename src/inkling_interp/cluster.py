"""Importable without torch; GPU visibility is set BEFORE worker startup."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def gpu_groups(visible, gpus_per_worker):
    devices = [x.strip() for x in visible.split(",") if x.strip()]
    if gpus_per_worker < 1 or not devices or len(devices) % gpus_per_worker:
        raise ValueError("Visible GPU count must be a positive multiple of --gpus-per-worker")
    if len(devices) != len(set(devices)):
        raise ValueError("Duplicate GPU identifiers")
    return [devices[i : i + gpus_per_worker] for i in range(0, len(devices), gpus_per_worker)]


def launch(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        try:
            visible = (
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
                )
                .strip()
                .replace("\n", ",")
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES or run on a node with nvidia-smi") from exc
    groups = gpu_groups(visible, args.gpus_per_worker)
    nodes = args.nodes
    if not 0 <= args.node_rank < nodes:
        raise ValueError("node-rank must be between zero and nodes-1")
    # Require the same number of visible GPUs on each node; no NCCL is needed.
    world_size = nodes * len(groups)
    children = []

    def stop_children(*unused):
        for child in children:
            if child.poll() is None:
                child.terminate()

    def interrupted(signum, unused_frame):
        print(f"Launcher PID {os.getpid()} received {signal.Signals(signum).name}; "
              "stopping workers", flush=True)
        # Enter the finally block immediately, including when stopped during the
        # startup loop. Never launch another worker after a stop request.
        raise SystemExit(128 + signum)

    def worker_error(local_rank, child):
        rank = args.node_rank * len(groups) + local_rank
        prefix = f"Worker rank {rank} (PID {getattr(child, 'pid', 'unknown')})"
        code = child.returncode
        if code < 0:
            name = signal.Signals(-code).name
            return RuntimeError(
                f"{prefix} terminated by {name} (signal {-code}, return code {code}). "
                "Signal termination may produce no Python traceback. "
                "This exit code does not identify the sender; inspect host logs."
            )
        return RuntimeError(f"{prefix} exited with status {code}; see its traceback")

    old_term = signal.signal(signal.SIGTERM, interrupted)
    old_int = signal.signal(signal.SIGINT, interrupted)
    try:
        for local_rank, group in enumerate(groups):
            rank = args.node_rank * len(groups) + local_rank
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(group),
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS=str(args.cpu_threads),
            )
            command = [
                sys.executable,
                "-m",
                "inkling_interp.cli",
                "run",
                args.stage,
                "--config",
                args.config,
                "--input",
                args.input,
                "--output",
                args.output,
                "--rank",
                str(rank),
                "--world-size",
                str(world_size),
            ]
            for name in ("means", "pairs", "model_id"):
                value = getattr(args, name, None)
                if value:
                    command += ["--" + name.replace("_", "-"), value]
            if args.passes is not None:
                command += ["--passes", str(args.passes)]
            if args.resume:
                command += ["--resume"]
            print(f"Starting rank {rank}/{world_size} on visible GPU(s) {group}", flush=True)
            children.append(subprocess.Popen(command, env=env))
        while True:
            statuses = [p.poll() for p in children]
            for local_rank, code in enumerate(statuses):
                if code not in (None, 0):
                    raise worker_error(local_rank, children[local_rank])
            if all(code is not None for code in statuses):
                break
            time.sleep(0.25)
    finally:
        stop_children()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
