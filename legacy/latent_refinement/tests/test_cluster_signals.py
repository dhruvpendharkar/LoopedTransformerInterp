"""Signal/error reporting checks; no checkpoint, CUDA, or real workers are used."""

import argparse
import signal

import pytest

from inkling_interp.cluster import launch


def arguments(tmp_path):
    return argparse.Namespace(
        gpus_per_worker=2, nodes=1, node_rank=0, cpu_threads=4,
        stage="smoke", config="unused.yaml", input="unused.jsonl", output=str(tmp_path),
        means=None, pairs=None, model_id=None, passes=None, resume=False,
    )


@pytest.mark.parametrize("code, message", [(-15, "SIGTERM"), (7, "status 7")])
def test_fast_worker_failure_names_rank_pid_and_cause(monkeypatch, tmp_path, code, message):
    class Failed:
        pid = 12345
        returncode = code

        def __init__(self, *args, **kwargs):
            pass

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr("inkling_interp.cluster.subprocess.Popen", Failed)
    with pytest.raises(RuntimeError) as caught:
        launch(arguments(tmp_path))
    text = str(caught.value)
    assert "rank 0" in text and "PID 12345" in text and message in text
    if code < 0:
        assert "does not identify the sender" in text


def test_launcher_sigterm_stops_children_and_exits_143(monkeypatch, tmp_path):
    children = []

    class Running:
        returncode = None

        def __init__(self, *args, **kwargs):
            children.append(self)

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def wait(self, timeout=None):
            return self.returncode

    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr("inkling_interp.cluster.subprocess.Popen", Running)
    monkeypatch.setattr("inkling_interp.cluster.time.sleep",
                        lambda _: signal.raise_signal(signal.SIGTERM))
    with pytest.raises(SystemExit) as caught:
        launch(arguments(tmp_path))
    assert caught.value.code == 143
    assert len(children) == 2 and all(c.returncode == -15 for c in children)
    assert signal.getsignal(signal.SIGTERM) == previous
