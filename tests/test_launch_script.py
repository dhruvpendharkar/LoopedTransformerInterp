"""Exercise the user-facing shell launcher without loading weights or using CUDA."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "launch_node.sh"


@pytest.fixture
def shell_job(tmp_path):
    log = tmp_path / "calls.jsonl"
    python = tmp_path / "fake python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['INKLING_TEST_CALLS'], 'a') as handle:\n"
        "    handle.write(json.dumps({'argv': sys.argv[1:], "
        "'gpus': os.environ['CUDA_VISIBLE_DEVICES'], "
        "'hf_home': os.environ['HF_HOME'], 'tmpdir': os.environ['TMPDIR'], "
        "'hub_kernels': os.environ['USE_HUB_KERNELS']}) + '\\n')\n"
        "if os.environ.get('INKLING_TEST_FAIL') in sys.argv[1:]:\n"
        "    sys.exit(7)\n"
    )
    python.chmod(0o755)
    inputs = tmp_path / "candidate prompts.jsonl"
    inputs.write_text("{}\n")
    env = dict(os.environ)
    # Do not depend on launch preferences inherited from the developer's shell.
    for name in (
        "CONFIG",
        "OUTPUT",
        "CANDIDATES",
        "INPUT",
        "CPU_THREADS",
        "RESUME",
        "MODEL_ID",
        "PASSES",
        "MEANS",
        "PAIRS",
        "NODES",
        "NODE_RANK",
        "FINALIZE",
        "DRY_RUN",
    ):
        env.pop(name, None)
    env.update(
        PYTHON=str(python),
        GPU_IDS="2,3,6,7",
        GPUS_PER_WORKER="2",
        STAGE="screen",
        INPUT=str(inputs),
        OUTPUT=str(tmp_path / "run results"),
        INKLING_TEST_CALLS=str(log),
    )

    def launch(overrides=None, args=()):
        result = subprocess.run(
            ["bash", str(SCRIPT), *args],
            cwd=tmp_path,
            env=env | (overrides or {}),
            text=True,
            capture_output=True,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return launch


def test_script_launches_selected_gpus_and_merges_after_success(shell_job):
    result, calls = shell_job()
    assert result.returncode == 0, result.stderr
    assert [call["argv"][2] for call in calls] == ["launch", "finalize"]
    assert all(call["gpus"] == "2,3,6,7" for call in calls)
    for call in calls:
        args = call["argv"]
        assert args[args.index("--input") + 1].endswith("candidate prompts.jsonl")
        assert args[args.index("--output") + 1].endswith("run results")


def test_script_does_not_merge_failed_workers(shell_job):
    result, calls = shell_job({"INKLING_TEST_FAIL": "launch"})
    assert result.returncode == 7
    assert len(calls) == 1 and calls[0]["argv"][2] == "launch"


def test_script_multi_node_leaves_merge_manual(shell_job):
    result, calls = shell_job({"NODES": "2", "NODE_RANK": "1"})
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1
    args = calls[0]["argv"]
    assert args[args.index("--nodes") + 1] == "2"
    assert args[args.index("--node-rank") + 1] == "1"
    assert "After every node finishes" in result.stdout


def test_script_passes_calibration_resume_and_model_overrides(shell_job):
    result, calls = shell_job(
        {
            "STAGE": "interventions",
            "RESUME": "1",
            "PASSES": "4",
            "MEANS": "/tmp/means.pt",
            "MODEL_ID": "thinkingmachines/Inkling-2-Mini",
        }
    )
    assert result.returncode == 0, result.stderr
    args = calls[0]["argv"]
    assert args[args.index("--means") + 1] == "/tmp/means.pt"
    assert args[args.index("--passes") + 1] == "4" and "--resume" in args
    assert all("--model-id" in call["argv"] for call in calls)


@pytest.mark.parametrize("args", [(), ("screen", "--input", "input.jsonl", "--output", "results")])
def test_script_dry_run_never_executes_python(shell_job, args):
    result, calls = shell_job({"DRY_RUN": "1", "INPUT": "/missing/input.jsonl"}, args)
    assert result.returncode == 0, result.stderr
    assert not calls
    assert "Running:" in result.stdout


def test_script_rejects_empty_gpu_selection(shell_job):
    result, calls = shell_job({"GPU_IDS": ""})
    assert result.returncode != 0
    assert "GPU_IDS is empty" in result.stderr
    assert not calls


def test_script_replaces_inherited_external_cache_locations(shell_job):
    result, calls = shell_job({"HF_HOME": "/outside/hf", "TMPDIR": "/outside/tmp"})
    assert result.returncode == 0, result.stderr
    for call in calls:
        assert Path(call["hf_home"]) == SCRIPT.parents[1] / ".cache/huggingface"
        assert Path(call["tmpdir"]) == SCRIPT.parents[1] / ".tmp"
        assert call["hub_kernels"] == "0"


def test_script_rejects_external_venv_symlink(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("launch_node.sh", "runtime_env.sh"):
        shutil.copy(SCRIPT.parent / name, scripts / name)
    (tmp_path / ".venv").symlink_to(SCRIPT.parents[1] / ".venv", target_is_directory=True)
    result = subprocess.run(
        ["bash", str(scripts / "launch_node.sh")],
        env=os.environ | {"DRY_RUN": "1"}, text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "is a symlink" in result.stderr
    assert "Running:" not in result.stdout


def test_full_pipeline_dry_run_previews_stages_without_running_python(tmp_path):
    result = subprocess.run(
        ["bash", str(SCRIPT.parent / "run_experiments.sh")],
        cwd=tmp_path,
        env=os.environ | {"DRY_RUN": "1", "PYTHON": "/missing/python", "GPU_IDS": "0,1,2,3"},
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    stages = [line.split(" | ")[0] for line in result.stdout.splitlines()
              if line.startswith("Stage: ")]
    assert stages == [f"Stage: {s}" for s in
                      ("smoke", "screen", "coda", "gates", "means", "interventions", "patches")]
    assert "--means results/varloop/means/control_means.pt" in result.stdout
    assert "--pairs data/raw/candidates.jsonl" in result.stdout
    assert "inkling_interp.cli analyze" in result.stdout


def test_d6_profile_uses_only_gpus_zero_to_three_and_fresh_outputs(tmp_path):
    # Runtime scripts resolve their checkout from their own path, not cwd.
    # Isolate the fixture from data left by real runs in the developer checkout.
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("launch_d6.sh", "run_experiments.sh", "launch_node.sh", "runtime_env.sh"):
        shutil.copy(SCRIPT.parent / name, scripts / name)
    env = dict(os.environ)
    for name in ("GPU_IDS", "GPUS_PER_WORKER", "OUTPUT", "SMOKE_INPUT", "SMOKE_COUNT", "CANDIDATES"):
        env.pop(name, None)
    result = subprocess.run(
        ["bash", str(scripts / "launch_d6.sh")], cwd=tmp_path,
        env=env | {"DRY_RUN": "1", "PYTHON": "/missing/python"},
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "GPUs: 0,1,2,3 | GPUs per worker: 2" in result.stdout
    assert "GPUs: 0,1,2,3,4" not in result.stdout
    assert "--count 2 --output data/raw/smoke-d6-gpu0-3.jsonl" in result.stdout
    assert "--input data/raw/smoke-d6-gpu0-3.jsonl --output results/varloop-d6-gpu0-3" in result.stdout
    assert "--means results/varloop-d6-gpu0-3/means/control_means.pt" in result.stdout
    assert "--run results/varloop-d6-gpu0-3 --output results/varloop-d6-gpu0-3/analysis" in result.stdout


@pytest.mark.parametrize("existing", [False, True])
def test_tmux_helper_uses_manual_server_without_changing_environment(tmp_path, existing):
    log = tmp_path / "tmux-calls.jsonl"
    tmux = tmp_path / "tmux"
    tmux.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['INKLING_TEST_CALLS'], 'a') as f:\n"
        "    f.write(json.dumps({'argv': sys.argv[1:], 'tmpdir': os.environ['TMPDIR'], "
        "'hf_home': os.environ['HF_HOME']}) + '\\n')\n"
        "if sys.argv[1] == 'has-session':\n"
        "    sys.exit(0 if os.environ['TEST_SESSION_EXISTS'] == '1' else 1)\n"
    )
    tmux.chmod(0o755)
    env = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "SESSION": "inkling-test", "TEST_SESSION_EXISTS": str(int(existing)),
        "INKLING_TEST_CALLS": str(log), "TMPDIR": "/existing/tmp", "HF_HOME": "/existing/hf",
    }
    env.pop("TMUX", None)
    result = subprocess.run(
        ["bash", str(SCRIPT.parent / "tmux_session.sh")],
        env=env, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    commands = [call["argv"][0] for call in calls]
    expected = ["has-session", "set-option", "set-window-option", "attach-session"]
    if not existing:
        expected.insert(1, "new-session")
    assert commands == expected
    assert calls[-1]["argv"] == ["attach-session", "-t", "inkling-test"]
    assert all(not {"-S", "-L", "-f"}.intersection(call["argv"]) for call in calls)
    assert all(call["tmpdir"] == "/existing/tmp" for call in calls)
    assert all(call["hf_home"] == "/existing/hf" for call in calls)


def test_pipeline_sigterm_is_not_logged_as_success(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("run_experiments.sh", "runtime_env.sh"):
        shutil.copy(SCRIPT.parent / name, scripts / name)
    data = tmp_path / "data/raw"
    data.mkdir(parents=True)
    for name in ("candidates.jsonl", "smoke.jsonl"):
        (data / name).write_text("{}\n")
    python = tmp_path / "fake-python"
    # Emulate a termination request while the shell waits for a successful child.
    # The previous EXIT-only trap misleadingly printed status=0 in this case.
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, signal\nos.kill(os.getppid(), signal.SIGTERM)\n"
    )
    python.chmod(0o755)
    env = dict(os.environ)
    for key in ("DRY_RUN", "CANDIDATES", "SMOKE_INPUT"):
        env.pop(key, None)
    result = subprocess.run(
        ["bash", str(scripts / "run_experiments.sh")], cwd=tmp_path,
        env=env | {"PYTHON": str(python)}, text=True, capture_output=True, timeout=15,
    )
    assert result.returncode == 143
    assert "Run received SIGTERM" in result.stdout + result.stderr
    log = next((tmp_path / "logs").glob("run-*.log")).read_text()
    assert "Run exited: status=143" in log
    assert "Run exited: status=0" not in log
    assert "Stage: smoke" not in log
