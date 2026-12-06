"""Run historical tests in their historical relative layout without editing them."""

from pathlib import Path

import pytest

ARCHIVE = Path(__file__).parent / "legacy" / "latent_refinement"


@pytest.fixture(autouse=True)
def archived_working_directory(request, monkeypatch):
    if Path(str(request.node.path)).resolve().is_relative_to(ARCHIVE.resolve()):
        monkeypatch.chdir(ARCHIVE)
