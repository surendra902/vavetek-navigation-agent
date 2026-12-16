from pathlib import Path

import pytest

from navigation.models import Scene

DATA = Path(__file__).resolve().parents[1] / "datasets"


@pytest.fixture
def scene():
    return Scene.read(DATA / "case_a.json")
