"""Exercise the diagnostic supervisor/signals on CPU; no GPU jobs or downloads."""
import json
import os
import runpy
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnose_cluster.py"


def command(output, duration):
    return [sys.executable, str(SCRIPT), "idle", "--duration", str(duration),
            "--output", str(output)]


def test_idle_control_runs_all_groups_without_importing_torch(tmp_path):
    output = tmp_path / "evidence"
    result = subprocess.run(command(output, 0.05),
                            env=os.environ | {"CUDA_VISIBLE_DEVICES": "0,1,2,3"},
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert len(summary["workers"]) == 2
    assert all(w["returncode"] == 0 and w["state"]["stage"] == "complete"
               for w in summary["workers"])
    for path in output.glob("worker-*.log"):
        assert "importing_torch" not in path.read_text()


def test_supervisor_records_and_honors_sigterm(tmp_path):
    output = tmp_path / "evidence"
    process = subprocess.Popen(command(output, 30),
                               env=os.environ | {"CUDA_VISIBLE_DEVICES": "0,1"},
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        events = output / "events.jsonl"
        while time.monotonic() < deadline:
            if events.exists() and '"worker_started"' in events.read_text():
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Supervisor did not start its CPU worker")
        process.terminate()
        stdout, stderr = process.communicate(timeout=20)
        assert process.returncode == 143, (stdout, stderr)
        rows = [json.loads(line) for line in events.read_text().splitlines()]
        received = next(row for row in rows if row["event"] == "received_signal")
        assert received["signal"] == signal.SIGTERM
        if hasattr(signal, "sigtimedwait"):
            assert received["sender_pid"] == os.getpid()
            assert received["sender_uid"] == os.getuid()
        summary = json.loads((output / "summary.json").read_text())
        assert summary["exit_status"] == 143
        assert all(w["returncode"] is not None for w in summary["workers"])
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=20)


def test_random_llama_control_is_finite_without_network_or_checkpoint():
    diagnostic = runpy.run_path(str(SCRIPT))
    with torch.inference_mode():
        model = diagnostic["tiny_models"](torch, ["cpu"])[0]
        logits = model(torch.arange(64)[None, :], use_cache=False).logits
    assert logits.shape == (1, 64, 256)
    assert torch.isfinite(logits).all()
