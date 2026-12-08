import os
from pathlib import Path

# Les tests écrivent leurs logs dans logs/tests.log, pas dans logs/api.log.
# À faire AVANT d'importer l'app : LOG_PATH est lu au moment de l'import de app.main.
os.environ.setdefault("LOG_PATH", str(Path(__file__).resolve().parent.parent / "logs" / "tests.log"))

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    # Le bloc `with` déclenche le lifespan : le modèle est chargé avant les tests
    with TestClient(app) as test_client:
        yield test_client
