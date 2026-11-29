from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable


def read_jsonl(path):
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from exc


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_jsonl(path, rows: Iterable):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


class Journal:
    """One writer per rank. A record is committed only after the entire prompt succeeds."""

    def __init__(self, root, stage, rank, world_size, signature, resume=False):
        self.root = Path(root) / stage
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f"rank-{rank:05d}.jsonl"
        manifest = self.root / f"rank-{rank:05d}.manifest.json"
        spec = dict(signature=signature, rank=rank, world_size=world_size)
        if manifest.exists():
            if not resume:
                raise FileExistsError(
                    f"Run exists: {manifest}; use --resume or a new output directory"
                )
            if json.loads(manifest.read_text()) != spec:
                raise ValueError(
                    "Resume configuration, input, code version, or worker topology changed"
                )
        else:
            if self.path.exists():
                raise ValueError(f"Missing manifest for {self.path}")
            write_json(manifest, spec)
        # A killed process may leave an incomplete final line. Repair only that line.
        if self.path.exists():
            data = self.path.read_bytes()
            if data and not data.endswith(b"\n"):
                end = data.rfind(b"\n") + 1
                self.path.write_bytes(data[:end])
        self.done = {row["id"] for row in read_jsonl(self.path)} if self.path.exists() else set()
        self.handle = self.path.open("a")

    def append(self, row):
        if row["id"] in self.done:
            raise ValueError(f"Duplicate prompt {row['id']}")
        self.handle.write(json.dumps(row, allow_nan=False) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.done.add(row["id"])

    def close(self):
        self.handle.close()


def merge_shards(root, stage, expected_ids):
    folder = Path(root) / stage
    manifests = [json.loads(p.read_text()) for p in sorted(folder.glob("rank-*.manifest.json"))]
    if not manifests:
        raise ValueError("No worker manifests found")
    world = manifests[0]["world_size"]
    if len(manifests) != world or {m["rank"] for m in manifests} != set(range(world)):
        raise ValueError("Missing worker manifests; wait for every node")
    if len({m["signature"] for m in manifests}) != 1:
        raise ValueError("Workers used different experiment configurations")
    rows = [r for p in sorted(folder.glob("rank-*.jsonl")) for r in read_jsonl(p)]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs in worker results")
    if set(ids) != set(expected_ids):
        raise ValueError(
            f"Incomplete output: missing={len(set(expected_ids) - set(ids))}, extra={len(set(ids) - set(expected_ids))}"
        )
    rows.sort(key=lambda r: r["id"])
    write_jsonl(folder / "merged.jsonl", rows)
    return rows
