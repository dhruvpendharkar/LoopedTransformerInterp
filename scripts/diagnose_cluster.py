#!/usr/bin/env python
"""Controlled node/loader comparisons; no inkling_interp imports.

Each invocation runs ONE control, on equally sized GPU groups. The standard-library
supervisor records resources and received signals, and honors stop requests.
Only the worker imports torch. All artifacts live in results/diagnostics by default.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

MODES = ("idle", "cuda", "tiny", "inkling-load", "inkling-forward")
STOP_SIGNALS = {signal.SIGTERM, signal.SIGINT}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(path)


def read_state(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def proc_status(pid):
    try:
        return {key: value.strip() for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                if ":" in line for key, value in [line.split(":", 1)]
                if key in {"Name", "VmRSS", "VmHWM", "Threads"}}
    except OSError:
        return {}


def tiny_models(torch, devices):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    config._attn_implementation = "eager"
    return [LlamaForCausalLM(config).eval().to(device=i, dtype=torch.bfloat16) for i in devices]


def worker(args):
    state_path = args.output / f"worker-{args.rank}.json"

    def state(stage, **values):
        write_json(state_path, dict(stage=stage, pid=os.getpid(), mode=args.mode,
                                   timestamp=time.time(), **values))
        print(json.dumps(dict(stage=stage, **values), default=str), flush=True)

    def stop(signum, frame):
        previous = read_state(state_path).get("stage")
        state("interrupted", signal=signum, previous_stage=previous)
        raise SystemExit(128 + signum)

    for signum in STOP_SIGNALS:
        signal.signal(signum, stop)
    state("starting")
    if args.mode == "idle":
        state("idle")
        time.sleep(args.duration)
        state("complete")
        return
    if args.mode.startswith("inkling-"):
        # Same PID, plain public auto-factory loader; no experiment hooks/runner.
        command = [sys.executable, str(Path(__file__).with_name("probe_upstream_loader.py")),
                   "--revision", args.revision, "--output", str(state_path),
                   "--backend-mode", "reference", "--max-memory-gib", "36"]
        if args.mode == "inkling-load":
            command.append("--skip-forward")
        os.execv(sys.executable, command)

    state("importing_torch")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    devices = list(range(torch.cuda.device_count()))
    for device in devices:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"Device {device} has no native BF16")
    torch.set_grad_enabled(False)
    state("cuda_ready", torch=torch.__version__, cuda_runtime=torch.version.cuda,
          gpus=[torch.cuda.get_device_name(i) for i in devices])
    if args.mode == "cuda":
        # Touch every allocated byte. A cached/virtual allocation alone is not a
        # comparable resident-memory control for the approximately 27 GiB/model GPU.
        buffers, matrices = [], []
        requested = int(args.memory_gib * 1024**3)
        for device in devices:
            state("allocating", device=device, requested_bytes=requested)
            free, _ = torch.cuda.mem_get_info(device)
            if requested + 2 * 1024**3 > free:
                raise RuntimeError(f"GPU {device}: insufficient free memory for control + headroom")
            remaining = requested
            while remaining:
                size = min(remaining, 256 * 1024**2)
                buffer = torch.empty(size // 2, dtype=torch.bfloat16, device=device)
                buffer.fill_(0.25)
                buffers.append(buffer)
                remaining -= size
            a = torch.full((2048, 2048), 0.25, dtype=torch.bfloat16, device=device)
            matrices.append((a, a.clone(), torch.empty_like(a)))
        state("holding_cuda_memory", memory_gib_per_gpu=args.memory_gib)
    else:
        models = tiny_models(torch, devices)
        state("running_tiny_llama", note="Random local weights; no HF downloads or quantization")
    start = time.monotonic()
    while time.monotonic() - start < args.duration:
        for device in devices:
            if args.mode == "cuda":
                a, b, c = matrices[device]
                torch.mm(a, b, out=c)
                if float(c[0, 0]) != 128.0:
                    raise RuntimeError(f"GPU {device}: incorrect BF16 matrix product")
            else:
                ids = torch.arange(64, device=device)[None, :]
                logits = models[device](ids, use_cache=False).logits
                if not torch.isfinite(logits).all():
                    raise RuntimeError(f"GPU {device}: nonfinite Llama logits")
            torch.cuda.synchronize(device)
        time.sleep(0.2)
    state("complete", allocated_bytes=[torch.cuda.memory_allocated(i) for i in devices])


def supervise(args):
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")]
    if not all(visible) or len(set(visible)) != len(visible) or len(visible) % args.gpus_per_worker:
        raise ValueError("GPU selection must be unique and divisible by --gpus-per-worker")
    groups = [visible[i:i + args.gpus_per_worker]
              for i in range(0, len(visible), args.gpus_per_worker)]
    args.output.mkdir(parents=True, exist_ok=False)
    events = (args.output / "events.jsonl").open("a", buffering=1)

    def event(kind, **values):
        record = dict(event=kind, time_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **values)
        events.write(json.dumps(record, default=str) + "\n")
        events.flush()
        os.fsync(events.fileno())

    event("start", mode=args.mode, node=platform.node(), pid=os.getpid(), uid=os.getuid(),
          gpu_groups=groups, duration=args.duration, memory_gib=args.memory_gib,
          python=sys.version, arguments=vars(args))
    for name in ("/proc/meminfo", "/proc/self/cgroup", "/sys/fs/cgroup/memory.max",
                 "/sys/fs/cgroup/memory.events"):
        try:
            event("host_snapshot", path=name, contents=Path(name).read_text())
        except OSError:
            pass
    print(f"Mode: {args.mode} | GPUs: {groups} | Evidence: {args.output}", flush=True)
    pending = []
    use_siginfo = hasattr(signal, "sigtimedwait") and hasattr(signal, "pthread_sigmask")
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS) if use_siginfo else None
    old_handlers = {}
    if not use_siginfo:
        for signum in STOP_SIGNALS:
            old_handlers[signum] = signal.signal(signum, lambda s, f: pending.append(s))

    def unblock_child():
        # Stop requests are deferred ONLY long enough to record them in the
        # supervisor. Children retain their normal signal delivery semantics.
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)

    children, handles = [], []
    result, stopping, started = 0, None, time.monotonic()
    try:
        for rank, group in enumerate(groups):
            handle = (args.output / f"worker-{rank}.log").open("w")
            handles.append(handle)
            command = [sys.executable, str(Path(__file__).resolve()), args.mode, "--worker",
                       "--rank", str(rank), "--duration", str(args.duration),
                       "--memory-gib", str(args.memory_gib), "--revision", args.revision,
                       "--output", str(args.output)]
            env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(group)}
            child = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                     preexec_fn=unblock_child if use_siginfo else None)
            children.append(child)
            event("worker_started", rank=rank, pid=child.pid, gpus=group)
        next_sample = 0
        while True:
            signum = None
            if use_siginfo:
                info = signal.sigtimedwait(STOP_SIGNALS, 0.2)
                if info:
                    signum = info.si_signo
                    event("received_signal", signal=signum, sender_pid=info.si_pid,
                          sender_uid=info.si_uid, si_code=info.si_code,
                          sender=proc_status(info.si_pid))
            else:
                time.sleep(0.2)
                if pending:
                    signum = pending.pop(0)
                    event("received_signal", signal=signum, sender_pid=None, sender_uid=None)
            statuses = [c.poll() for c in children]
            failure = next((code for code in statuses if code not in (0, None)), None)
            if stopping is None and (signum or failure is not None or
                                     time.monotonic() - started > args.timeout):
                result = 128 + signum if signum else (128 - failure if failure and failure < 0
                                                    else failure or 124)
                reason = "received_signal" if signum else "worker_failure" if failure else "timeout"
                event("stopping_children", reason=reason, statuses_before_cleanup=statuses)
                stopping = time.monotonic()
                for child in children:
                    if child.poll() is None:
                        child.terminate()
            if all(code is not None for code in statuses):
                break
            if stopping is not None and time.monotonic() - stopping > 10:
                for child in children:
                    if child.poll() is None:
                        event("cleanup_sigkill", pid=child.pid)
                        child.kill()
            if time.monotonic() >= next_sample:
                sample = dict(workers=[dict(rank=i, pid=c.pid, status=c.poll(),
                                           process=proc_status(c.pid),
                                           state=read_state(args.output / f"worker-{i}.json"))
                                      for i, c in enumerate(children)])
                try:
                    query = subprocess.run(
                        ["nvidia-smi", "-i", ",".join(visible),
                         "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
                    sample["nvidia_smi"] = query.stdout.strip()
                    sample["nvidia_smi_error"] = query.stderr.strip()
                except (OSError, subprocess.TimeoutExpired) as exc:
                    sample["nvidia_smi_error"] = str(exc)
                event("resources", **sample)
                print("Stages:", [w["state"].get("stage", "starting") for w in sample["workers"]],
                      flush=True)
                next_sample = time.monotonic() + 5
        summary = dict(mode=args.mode, exit_status=result,
                       workers=[dict(rank=i, pid=c.pid, returncode=c.wait(),
                                     state=read_state(args.output / f"worker-{i}.json"))
                                for i, c in enumerate(children)])
        write_json(args.output / "summary.json", summary)
        event("finished", **summary)
        print(f"Finished: status={result}. Read {args.output / 'summary.json'}", flush=True)
        return result
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()
        events.close()
        if use_siginfo:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        else:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--memory-gib", type=float, default=27)
    parser.add_argument("--gpus-per-worker", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--revision", default="91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.duration, args.timeout, args.memory_gib, args.gpus_per_worker) <= 0:
        parser.error("duration, timeout, memory-gib and gpus-per-worker must be positive")
    if args.output is None:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = Path("results/diagnostics") / f"{stamp}-{args.mode}-{os.getpid()}"
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
    else:
        raise SystemExit(supervise(args))


if __name__ == "__main__":
    main()
