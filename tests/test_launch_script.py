"""Exercise the user-facing shell launcher without loading weights or using CUDA."""

import json
import os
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
        "'gpus': os.environ['CUDA_VISIBLE_DEVICES']}) + '\\n')\n"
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
