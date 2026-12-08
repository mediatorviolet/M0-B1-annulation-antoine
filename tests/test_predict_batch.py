"""Tests de la route /predict/batch."""

import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURES = json.loads((ROOT_DIR / "model" / "model_info.json").read_text(encoding="utf-8"))["features"]

# Les mêmes 10 réservations du CSV que dans test_predict.py
CSV_ROWS = (
    pd.read_csv(ROOT_DIR / "data" / "hotel_bookings_sample.csv")[FEATURES]
    .dropna()
    .sample(10, random_state=42)
    .to_dict(orient="records")
)


@pytest.fixture
def reservation_valide() -> dict:
    return json.loads((ROOT_DIR / "data" / "exemple_reservation.json").read_text(encoding="utf-8"))


def test_batch_renvoie_une_prediction_par_reservation_dans_l_ordre(client):
    response = client.post("/predict/batch", json=CSV_ROWS)

    assert response.status_code == 200
    body = response.json()
    assert len(body) == len(CSV_ROWS)
    # Chaque résultat, à sa position, est celui du modèle appelé directement
    model = joblib.load(ROOT_DIR / "model" / "cancellation_model.joblib")
    attendues = model.predict_proba(pd.DataFrame(CSV_ROWS))[:, 1]
    for resultat, attendue in zip(body, attendues):
        assert resultat["probabilite_annulation"] == pytest.approx(attendue, abs=1e-6)
        assert resultat["annulation"] == (resultat["probabilite_annulation"] > 0.5)


def test_batch_liste_vide_renvoie_422(client):
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_batch_une_reservation_invalide_refuse_tout_le_lot(client, reservation_valide):
    invalide = {**reservation_valide, "adults": -1}
    lot = [reservation_valide, reservation_valide, reservation_valide, invalide]

    response = client.post("/predict/batch", json=lot)

    assert response.status_code == 422
    # L'erreur désigne la 4e réservation (indice 3) et le champ fautif
    assert response.json()["detail"][0]["loc"] == ["body", 3, "adults"]


def test_batch_trop_de_reservations_renvoie_422(client, reservation_valide):
    assert client.post("/predict/batch", json=[reservation_valide] * 1001).status_code == 422
