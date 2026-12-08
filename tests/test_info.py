"""Tests de la route /info."""

from app.schemas import Booking


def test_info_decrit_le_modele(client):
    response = client.get("/info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "cancellation_model"
    assert body["trained_on"] == "2026-10-27"
    # Le schéma de l'API et le modèle attendent exactement les mêmes colonnes
    assert set(body["features"]) == set(Booking.model_fields)
