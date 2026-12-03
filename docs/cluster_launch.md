# User-launched, repository-contained cluster run

## Current d6 profile

After the node reboot, the user reported that the CUDA control completed with
status 0. The d6 profile now uses **GPUs 0–3**, with workers on `(0,1)` and
`(2,3)`. GPUs **4,5,6** are reserved for the user's other project.
A separate two-prompt smoke sample exercises both workers. A fresh
`results/varloop-d6-gpu0-3/` directory preserves the previous three-worker d6 run
and partial d4 run and avoids incompatible resume manifests. The repository
environment and checkpoint cache are already present on the shared home filesystem.

In your current d6 SSH shell:

```bash
cd ~/LoopedTransformerInterp
git pull --ff-only
tmux new-session -s inkling-d6
```

Inside the new tmux session, recheck GPU availability, then launch yourself:

```bash
cd ~/LoopedTransformerInterp
tmux set-window-option remain-on-exit on
nvidia-smi
GPU_IDS=0,1,2,3 bash scripts/launch_d6.sh
```

The explicit `GPU_IDS` setting also replaces `GPU_IDS=0,1` left over from the
single-pair diagnostic. It limits every stage of this job to GPUs 0–3.

No setup reinstall is needed for the verified existing environment (Python
3.12.3, PyTorch 2.14.1+cu126, Transformers 5.24.0). For a genuinely fresh clone,
run `bash scripts/setup_node.sh` before launching.

Detach using **Ctrl-b**, then **d**. To reattach, SSH to **d6** and run:

```bash
tmux attach -t inkling-d6
```

To inspect it:

```bash
tmux ls
tmux list-panes -t inkling-d6 \
  -F '#{pane_dead} #{pane_dead_status} #{pane_current_command}'
```

The optional `bash scripts/tmux_session.sh` helper creates or attaches the same
default-server session and enables `remain-on-exit`. It respects your normal
tmux configuration and shell and changes only the target session/window settings.
An ordinary script failure returns to the interactive shell; if the shell exits,
its dead pane remains available. This does not prevent an external process from
killing the tmux server or node/container. Logs remain in `logs/`, and the
pipeline logs its exit status on ordinary exits. To replace an exited pane:

```bash
tmux respawn-pane -t inkling-d6:0.0
```

Earlier helper versions used `.tmp/tmux-d6.sock`, a separate server invisible to
plain `tmux ls` / `tmux attach`. If you need an old session, inspect it with
`tmux -S "$PWD/.tmp/tmux-d6.sock" ls`. The current helper uses no custom socket.

Preview the d6 commands without starting a model or downloading files:

```bash
DRY_RUN=1 bash scripts/launch_d6.sh
```

### If a worker exits with status -15

For user-launched comparisons that separate node/CUDA/Transformers controls from
Inkling loading, follow [the diagnostic workflow](cluster_diagnostics.md).

Python's subprocess return code `-15` means the worker was terminated by
`SIGTERM`. It does not identify the sender or establish why the signal was sent.
The launcher stops the remaining workers after a failure, so subsequent worker
terminations can be cleanup rather than separate incidents. If the launcher
itself receives SIGTERM/SIGINT, it cleans up and exits with status 143/130.
The shell pipeline now records those signal exits explicitly; an earlier
EXIT-only trap could misleadingly log `status=0` on termination.

The manually launched d6 run on December 2 started smoke at **22:40:35 UTC** and
stopped at **22:41:15 UTC** (2:41:15 p.m. PST), during approximately 39% weight
loading. The existing tmux shell survived, no experiment workers remained on
inspection, and no result records were produced. Evidence is in
`logs/run-20261202T224035Z-3362815.log`. No Python/CUDA failure preceded the signal
in that log. The sender was not captured for this run; previous root-sender
records from other runs do not establish the sender here.

For host-side diagnosis, provide an administrator the node **d6**, this timestamp
and log, your UID **1000819**, and the observation that the manually started
job received SIGTERM. Ask whether a cleanup/resource process or an operator
terminated the job and why. The application cannot recover the sender from a
subprocess exit code after the worker is gone. Host memory observed after the
failure is not a measurement of peak usage or proof about resource policies.

## Previous d4 profile and installation

The December 2 terminal snapshot showed **d4**, with GPUs **0,1,2,3** at 0%
utilization and approximately 47–48 MiB used each. GPUs 4–7 were occupied.
The scripts therefore select two replicas: worker 0 uses GPU 0/1 and worker 1
uses GPU 2/3. These observations are not a reservation; recheck before running.

No agent launches the GPU job. Run these commands yourself. From your laptop:

```bash
ssh -i ~/dhruv_darrell_group dhruvpendharkar@d4.ist.berkeley.edu
```

On d4, reuse the actual repository directory, or clone it if absent:

```bash
cd ~
if [ ! -d LoopedTransformerInterp/.git ]; then
  git clone https://github.com/dhruvpendharkar/LoopedTransformerInterp.git
fi
cd ~/LoopedTransformerInterp
git pull --ff-only
# Remove only the old symlink, if present; leave its target environment intact.
if [ -L .venv ]; then unlink .venv; fi
bash scripts/tmux_session.sh
```

Inside that tmux session:

```bash
cd ~/LoopedTransformerInterp
bash scripts/setup_node.sh
nvidia-smi
# Confirm GPUs 0–3 are still free, then launch:
GPU_IDS=0,1,2,3 bash scripts/run_experiments.sh
```

Setup needs Python 3.11+, pip (or an installed uv), network access, and disk space
for the environment and checkpoint. It installs PyTorch 2.14.1 with CUDA 12.6
wheels and the project's pinned Transformers 5.24.0. It runs CPU tests with no
visible GPUs. It uses uv to support cluster Python builds without `ensurepip`.
An existing uv executable can be used; otherwise its bootstrap files go in
`.tools/`. The environment is a real `.venv/` directory inside this checkout.

Detach with **Ctrl-b**, then **d**. Reattach with:

```bash
bash scripts/tmux_session.sh
```

The run performs these steps, stopping immediately on failure:

1. Generate 2,000 choice and 2,000 direct-answer candidates if the combined
   candidate file is absent; create a two-prompt smoke sample if absent.
2. Download the pinned checkpoint once into the repository cache.
3. Run and finalize smoke, then screen, on the same two GPU groups.
4. Check that screening found Loop-Required targets and matched Loop-Invariant
   controls. If not, stop and inspect `results/varloop/cohort_report.json`; the
   launcher does not relax cohort definitions to force the experiments to run.
5. Run and finalize coda, gates, means, interventions, and patches. Control means
   feed the mean-message intervention; the candidate pool supplies patch donors.
6. Write the analysis tables and figures.

The launcher defaults to `RESUME=1`. Resume with the same command and unchanged
inputs/config/GPU grouping. The runner checks matching manifests. To start a
separate experiment, choose a fresh output directory; when changing a cohort's
upstream data, start a fresh run rather than mixing artifacts.

```bash
GPU_IDS=0,1,2,3 OUTPUT=results/varloop-new bash scripts/run_experiments.sh
# Preview every stage without model loading or downloads:
DRY_RUN=1 bash scripts/run_experiments.sh
# Or run only smoke, using the prepared smoke prompts:
STAGE=smoke OUTPUT=results/smoke bash scripts/launch_node.sh
```

Edit `GPU_IDS`, `GPUS_PER_WORKER`, `OUTPUT`, and other settings at the top of
`scripts/run_experiments.sh`; environment overrides work too. `COUNT` controls
generation only when the candidate file is absent. The full pipeline is a
single-node workflow; `launch_node.sh` retains its explicit multi-node options.
Flagship transfer, external benchmark imports, and T4/T5 exploration remain
separate commands in the README.

## Storage layout

| Repository path | Contents |
| --- | --- |
| `.venv/` | Installed Python environment |
| `.tools/` | uv bootstrap, when needed |
| `.cache/` | Checkpoint, datasets, framework, compiler, and installer caches |
| `.tmp/` | Temporary downloads, installation files, and CPU-test scratch space |
| `configs/rtx6000.yaml` | Research revision `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`, 36 GiB/GPU budget |
| `data/raw/` | Generated/imported prompts and smoke sample |
| `results/varloop-d6-gpu0-3/` | Current d6 smoke records, stage shards, manifests, cohorts, calibration, analysis |
| `results/varloop/`, `results/varloop-d6/` | Earlier d4/d6 runs, preserved |
| `logs/run-*.log` | Timestamped combined stdout/stderr |

Runtime outputs are ignored by Git. The scripts override inherited cache/temp
environment variables and reject symlinked top-level runtime directories.
They do not depend on `/data/local/dhruvpendharkar/inkling-interp`, copy its old
results, or delete its contents. A new repository cache downloads the checkpoint
again. All project-managed runtime files live in this checkout by default;
the system Python, GPU driver, and system executables remain system installations.
