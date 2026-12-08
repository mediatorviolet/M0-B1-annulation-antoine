"""Tests de la route /predict."""

import json
from pathlib import Path
from typing import get_args

import joblib
import pandas as pd
import pytest

from app.schemas import HotelType

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURES = json.loads((ROOT_DIR / "model" / "model_info.json").read_text(encoding="utf-8"))["features"]

# 10 vraies réservations du CSV, réduites aux 15 colonnes du modèle.
# dropna() : quelques lignes n'ont pas de pays, et NaN n'est pas du JSON valide.
CSV_ROWS = (
    pd.read_csv(ROOT_DIR / "data" / "hotel_bookings_sample.csv")[FEATURES]
    .dropna()
    .sample(10, random_state=42)
    .to_dict(orient="records")
)


@pytest.fixture
def reservation_valide() -> dict:
    """La réservation d'exemple livrée avec le repo (nouvelle copie à chaque test)."""
    return json.loads((ROOT_DIR / "data" / "exemple_reservation.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    """Le modèle chargé directement, sans passer par l'API : sert de référence."""
    return joblib.load(ROOT_DIR / "model" / "cancellation_model.joblib")


# --- Cas nominal ---------------------------------------------------------------


def test_predict_reservation_valide(client, reservation_valide):
    response = client.post("/predict", json=reservation_valide)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"annulation", "probabilite_annulation"}
    assert isinstance(body["annulation"], bool)
    assert 0 <= body["probabilite_annulation"] <= 1
    # Cohérence : le modèle prédit « annulée » quand la probabilité dépasse 0,5
    assert body["annulation"] == (body["probabilite_annulation"] > 0.5)


@pytest.mark.parametrize("hotel", get_args(HotelType))
def test_predict_les_deux_types_d_hotel(client, reservation_valide, hotel):
    reservation_valide["hotel"] = hotel

    response = client.post("/predict", json=reservation_valide)

    assert response.status_code == 200
    assert 0 <= response.json()["probabilite_annulation"] <= 1


@pytest.mark.parametrize("reservation", CSV_ROWS, ids=lambda r: f"{r['hotel']}-{r['country']}-{r['lead_time']}j")
def test_predict_fidele_au_modele_sur_le_csv(client, model, reservation):
    """L'API doit renvoyer exactement ce que renvoie le modèle appelé directement."""
    response = client.post("/predict", json=reservation)

    assert response.status_code == 200
    attendu = model.predict_proba(pd.DataFrame([reservation]))[0, 1]
    assert response.json()["probabilite_annulation"] == pytest.approx(attendu, abs=1e-6)


# --- Cas d'erreur : 422 ----------------------------------------------------------


@pytest.mark.parametrize(
    "champ, valeur",
    [
        ("hotel", "Hôtel de la Plage"),  # type d'hôtel inconnu
        ("adults", -1),  # nombre négatif
        ("lead_time", -5),
        ("adr", -10.0),
        ("deposit_type", "Chèque"),  # valeur hors liste
        ("arrival_date_month", "Juillet"),  # mois en français
        ("country", "france"),  # mauvais format de code pays
        ("children", "deux"),  # mauvais type
        ("lead_time", 99_999),  # ordre de grandeur absurde
    ],
)
def test_predict_valeur_invalide_renvoie_422(client, reservation_valide, champ, valeur):
    reservation_valide[champ] = valeur

    response = client.post("/predict", json=reservation_valide)

    assert response.status_code == 422


def test_predict_champ_manquant_renvoie_422(client, reservation_valide):
    del reservation_valide["hotel"]

    response = client.post("/predict", json=reservation_valide)

    assert response.status_code == 422


def test_predict_champ_inconnu_renvoie_422(client, reservation_valide):
    reservation_valide["nom_client"] = "Dupont"

    response = client.post("/predict", json=reservation_valide)

    assert response.status_code == 422


def test_le_service_tient_apres_une_erreur(client, reservation_valide):
    assert client.post("/predict", json={"hotel": "Motel"}).status_code == 422

    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=reservation_valide).status_code == 200
