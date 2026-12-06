import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from inkling_eval.io import write_json


def test_concurrent_metadata_writes_are_atomic_and_do_not_share_temporary_files(tmp_path):
    path = tmp_path / "preparation.json"
    values = [dict(writer=i, payload=list(range(100))) for i in range(32)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda value: write_json(path, value), values))
    assert json.loads(path.read_text()) in values
    assert list(tmp_path.iterdir()) == [path]


def test_failed_serialization_preserves_previous_metadata_and_removes_temporary_file(tmp_path):
    path = tmp_path / "metadata.json"
    write_json(path, dict(valid=True))
    with pytest.raises(ValueError):
        write_json(path, dict(invalid=float("nan")))
    assert json.loads(path.read_text()) == dict(valid=True)
    assert list(tmp_path.iterdir()) == [path]
