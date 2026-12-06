import json
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from inkling_eval.cluster import gpu_plan, launch


def test_launcher_dry_run_uses_only_gpus_zero_through_three(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/launch_calibration.sh"
    env = dict(os.environ, DRY_RUN="1")
    env.pop("GPU_IDS", None)
    result = subprocess.run(
        ["bash", str(script)], env=env, cwd=tmp_path, text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert "GPUs=0,1,2,3; group size=2" in result.stdout
    assert "configs/pilot.yaml" in result.stdout


def test_gpu_plan_checks_actual_compute_processes(monkeypatch):
    def run(command, **kwargs):
        if "--query-compute-apps=gpu_uuid,pid" in command:
            return Namespace(stdout="GPU-b, 100\n")
        return Namespace(stdout="0, GPU-a, 49140, 48, 0\n1, GPU-b, 49140, 48, 0\n")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="occupied"):
        gpu_plan("0,1", 2)
    with pytest.raises(ValueError):
        gpu_plan("0,0", 2)


def test_supervisor_records_signal_failure_and_stops_other_worker(tmp_path, monkeypatch):
    plan = dict(node="fake", groups=[["0", "1"], ["2", "3"]], gpu_uuids={})
    monkeypatch.setattr("inkling_eval.cluster.gpu_plan", lambda *a: plan)
    children = []
    environments = []

    class Child:
        def __init__(self, command, env, **kwargs):
            environments.append(env)
            children.append(self)
            self.pid = 123 + len(children)
            self.returncode = -15 if len(children) == 1 else None
            self.terminated = False

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", Child)
    args = Namespace(
        output=tmp_path, config=Path("unused"), gpu_ids="0,1,2,3", gpus_per_worker=2, cpu_threads=8
    )
    with pytest.raises(RuntimeError, match="status=-15"):
        launch(args, dict(episodes=[{}, {}], tasks=[{}, {}]))
    assert children[1].terminated
    assert [e["CUDA_VISIBLE_DEVICES"] for e in environments] == ["0,1", "2,3"]
    assert json.loads((tmp_path / "run_status.json").read_text())["status"] == "failed"
