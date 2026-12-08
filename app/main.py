"""API de prédiction d'annulation — Escale Atlantique (mission FastIA)."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import Booking, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "model" / "cancellation_model.joblib"))

# Objets partagés par toutes les requêtes (ici : le modèle)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Exécuté UNE fois au démarrage : on charge le modèle en mémoire
    state["model"] = joblib.load(MODEL_PATH)
    yield
    # Exécuté à l'arrêt du serveur
    state.clear()


app = FastAPI(
    title="Escale Atlantique — Prédiction d'annulation",
    description="Estime la probabilité qu'une réservation soit annulée.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_model():
    """Renvoie le modèle chargé au démarrage (503 s'il n'est pas disponible)."""
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return model


@app.get("/health")
def health() -> dict:
    """Le service est-il en vie, et le modèle chargé ?"""
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: Booking) -> PredictionResponse:
    """Prédit l'annulation d'une réservation."""
    # 1. Le modèle chargé une seule fois par le lifespan
    model = get_model()

    # 2. Réservation → DataFrame d'UNE ligne, colonnes dans l'ordre de l'entraînement
    X = pd.DataFrame([booking.model_dump()])[list(model.feature_names_in_)]

    # 3. Le pipeline encode lui-même, puis prédit
    #    predict → array([0]) ; predict_proba → array([[proba_non_annulée, proba_annulée]])
    annulation = model.predict(X)[0]
    idx_annulation = list(model.classes_).index(1)  # colonne de la classe « annulée »
    probabilite = model.predict_proba(X)[0, idx_annulation]

    # 4. Types numpy → types Python (sinon non sérialisables en JSON)
    return PredictionResponse(annulation=bool(annulation), probabilite_annulation=float(probabilite))
