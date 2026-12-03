# Separate node failures from Inkling loading failures

## Observed d6 result: model-independent SIGTERM

The user ran the controls manually on December 2, 2026. Reading the saved
artifacts established:

| Control | Observed result |
| --- | --- |
| `idle`, GPUs 0/1 | Completed 120 seconds, exit status 0 |
| `cuda`, same GPUs | SIGTERM received about 19.3 seconds after startup; exit status 143 |
| Signal sender | UID **0**, PID **3414790**, raw signal code **0**, at **23:03:02.071228 UTC** (3:03:02 p.m. PST) |
| Last CUDA sample | Approximately **28,020 MiB used** and **20,520 MiB free** per GPU; worker RSS **953,712 kB** |
| Worker stage | Resident-memory/BF16-matmul control; no Transformers, checkpoint, or Inkling import; no preceding CUDA exception in its log |

Evidence directories under `results/diagnostics/` are
`20261202T230042Z-idle-3410030` and `20261202T230242Z-cuda-3414472`.
The CUDA supervisor PID was **3414472**, worker PID **3414477**, and job UID
**1000819**. The supervisor recorded the received signal before initiating its
own worker cleanup. Repeated worker signal messages during teardown are not
evidence of additional independent initial terminations.

**This termination does not require Inkling weights, quantization, architecture,
or our experiment stack.** A root-originated stop was observed in the control.
The sender's process metadata was unavailable when sampled, so the record does
not distinguish an operator from an automated service or identify its reason.
The free-memory sample is not proof about allocation limits or host policies.
Further Inkling loads are unnecessary to establish this model-independent
reproduction. Ask a host administrator to identify the recorded sender/action
at the timestamp above.

After the subsequent node reboot, the user reported that the CUDA control
completed with status 0. The earlier termination did not reproduce in that
post-reboot control. Its original cause remains unconfirmed. The current
experiment allocation is GPUs **0–3**; GPUs **4–6** belong to the user's other project.

## Diagnostic procedure

The December 2, 22:50:53 UTC run received SIGTERM in both its pipeline and
launcher. That establishes a stop request, not the sender's identity or cause.
The same symptoms can result from a resource policy reacting to loading, an
operator action, or a problem in the model/runtime that triggers a watchdog.

`scripts/diagnose_node.sh` runs one controlled comparison at a time. Its worker
and supervisor do not import our experiment package. Use your working, manually
created tmux session. Recheck that the selected GPUs are free. No agent launches
the GPU controls.

```bash
cd ~/LoopedTransformerInterp
git pull --ff-only
nvidia-smi
export GPU_IDS=0,1
```

Run the following **separately**, inspecting the summary after each. Stop at the
first failure so you can compare evidence without repeated model loads.

```bash
# No torch import, CUDA allocation, or checkpoint: session/process control.
bash scripts/diagnose_node.sh idle

# Standard BF16 matmul, with 27 GiB allocated AND touched on each selected GPU.
bash scripts/diagnose_node.sh cuda

# Random tiny Llama on each GPU: Transformers inference with no checkpoint,
# modelopt metadata, download, or Inkling modules.
bash scripts/diagnose_node.sh tiny

# Original pinned Inkling, upstream auto factory, BF16, eager backends, no hooks.
# Load only: do not execute a model forward.
bash scripts/diagnose_node.sh inkling-load

# Run only after loading completes: add one no-cache T1 forward.
bash scripts/diagnose_node.sh inkling-forward
```

The controls hold/run for **120 seconds** by default, longer than the recent
loading-time failures. Model loading/forward have a **600-second supervisor
timeout** by default; a supervisor timeout is logged explicitly and returns 124.
Change those durations with `--duration` and `--timeout`. These are short
diagnostic controls, not long hardware reliability certifications. The CUDA
control checks free memory and requires 2 GiB headroom before allocation.

If single-replica comparisons pass, test the current two-worker concurrency
level with GPUs 0–3 still free:

```bash
GPU_IDS=0,1,2,3 bash scripts/diagnose_node.sh cuda
GPU_IDS=0,1,2,3 bash scripts/diagnose_node.sh tiny
GPU_IDS=0,1,2,3 bash scripts/diagnose_node.sh inkling-load
```

Each two-GPU group gets its own worker, matching the two replicas in the current d6
experiment launch. Inputs/configuration and kernel flags remain fixed across
the comparison. The 27 GiB control matches approximate **resident GPU memory**,
not transient CPU conversion buffers, CPU work, checkpoint I/O, or every CUDA
operation of the real loader. The tiny model isolates basic Transformers GPU
inference, not large-checkpoint decoding. An analogous small control passing
does not prove the entire driver/cluster or large-model path is correct.

## Interpretation

| Observation | What it establishes / next comparison |
| --- | --- |
| Idle receives SIGTERM | Inkling and CUDA are unnecessary to trigger that termination. Inspect process/session cleanup and host policies. |
| Idle passes; CUDA control fails | Inkling loading is unnecessary. Compare driver/device errors and memory/utilization policy. |
| CUDA passes; tiny Llama fails | Basic matmul/memory works, but the Transformers inference/runtime path warrants investigation. |
| Other controls pass; Inkling load fails | Narrowed to Inkling checkpoint conversion/loading, its additional resource profile, or policies reacting to it. This alone does not establish bad weights. |
| Inkling loads; only forward fails | The observed failure requires something after loading; focus on the forward path. |
| One replica passes; two fail | Concurrency or aggregate resources matter. Inspect peak process RAM, GPU allocation, and resource limits. |
| The identical pinned test passes elsewhere, fails on d6 | Supports a node/environment-specific difference. Compare versions, drivers, GPUs and host policies before attributing it. |

For a cross-node comparison, use the same checkout/environment, checkpoint
revision, GPU generation, number of workers, memory budget, and command. Keep
per-run evidence directories separate. Do not launch onto occupied GPUs.

## Evidence and signals

Each invocation prints a unique directory under `results/diagnostics/`:

- `events.jsonl`: node, supervisor/worker PIDs, topology, initial host memory and
  readable cgroup information, sampled worker RAM/high-water marks, selected-GPU
  NVML telemetry, signals, cleanup decisions, and exit statuses.
- `worker-N.log`: complete worker stdout/stderr, including loader warnings and
  actual Python/CUDA exceptions.
- `worker-N.json`: last stage or successful result, updated atomically. The
  upstream probe includes loading integrity and backend information.
- `summary.json`: final status and per-worker results. Status 0 represents
  successful completion of that control, not successful planned experiments.

On Linux, the standard-library supervisor uses `sigtimedwait` to capture
SIGTERM/SIGINT sender PID, UID, and raw signal code **when it receives the
signal**. It then honors the stop request, terminates workers, and exits
143/130. Children do not inherit its temporary stop-signal blocking. The
supervisor distinguishes its own cleanup TERM/KILL from an initial failure.
On platforms without siginfo support, sender fields are null.

The sender may be gone or invisible in the container's PID namespace. A signal
delivered only to a worker will not provide sender identity to the supervisor;
neither will SIGKILL or a container/node shutdown. A failed worker's state/log
and return code are still recorded if the supervisor survives. No summary means
the supervisor may also have been killed; inspect its last event and host logs.
This is evidence collection, not an attempt to ignore or evade stop requests.

## Why the modelopt warning is not the verdict

In Transformers 5.24.0, the [generic quantizer check](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/quantizers/auto.py)
logs this warning and returns false for an unregistered quantizer. Separately,
the [Inkling conversion mapping](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/conversion_mapping.py)
uses [Inkling2LoopDequantizeExperts](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/core_model_loading.py)
to expand the original NVFP4/MXFP8 expert tensors into floating point. The warning
is not itself an exception or evidence that weights were left uninitialized.
It also does not prove that conversion completed correctly. The load-only test
checks the returned loading information and saves it only after loading succeeds.
Keep the checkpoint metadata intact for this comparison.
