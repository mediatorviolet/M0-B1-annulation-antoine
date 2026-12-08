"""API de prédiction d'annulation — Escale Atlantique (mission FastIA)."""

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from loguru import logger

from app.logging_config import setup_logging
from app.schemas import Booking, ModelInfo, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT_DIR / "model" / "cancellation_model.joblib"))
MODEL_INFO_PATH = MODEL_PATH.parent / "model_info.json"  # la fiche est rangée à côté du modèle
LOG_PATH = Path(os.getenv("LOG_PATH", ROOT_DIR / "logs" / "api.log"))

# Objets partagés par toutes les requêtes (ici : le modèle)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Exécuté UNE fois au démarrage : on configure les logs et on charge le modèle en mémoire
    setup_logging(LOG_PATH)
    state["model"] = joblib.load(MODEL_PATH)
    state["model_info"] = json.loads(MODEL_INFO_PATH.read_text(encoding="utf-8"))
    logger.info("Modèle chargé depuis {} (version {})", MODEL_PATH, state["model_info"]["version"])
    yield
    # Exécuté à l'arrêt du serveur
    state.clear()
    logger.info("Arrêt du service")


app = FastAPI(
    title="Escale Atlantique — Prédiction d'annulation",
    description="Estime la probabilité qu'une réservation soit annulée.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def log_validation_error(request: Request, exc: RequestValidationError):
    """Journalise les entrées refusées (422), puis renvoie la réponse standard de FastAPI."""
    champs = [".".join(str(loc) for loc in err["loc"]) for err in exc.errors()]
    logger.warning("{} {} | entrée refusée (422) | champs en erreur : {}", request.method, request.url.path, champs)
    return await request_validation_exception_handler(request, exc)


def get_model():
    """Renvoie le modèle chargé au démarrage (503 s'il n'est pas disponible)."""
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return model


def predire(model, bookings: list[Booking]) -> list[PredictionResponse]:
    """N réservations → N prédictions, en UN seul appel au modèle."""
    # 1. Objets Pydantic → dicts → DataFrame de N lignes. Le pipeline sélectionne
    #    ses colonnes par leur nom : on les remet dans l'ordre vu à l'entraînement
    #    (une KeyError ici signalerait un schéma désaligné avec le modèle).
    X = pd.DataFrame([b.model_dump() for b in bookings])[list(model.feature_names_in_)]

    # 2. Le pipeline encode et impute lui-même, puis prédit.
    #    predict → array([0, 1, …]) ; predict_proba → une ligne par réservation, une colonne par classe
    annulations = model.predict(X)
    idx_annulation = list(model.classes_).index(1)  # colonne de la classe « annulée »
    probabilites = model.predict_proba(X)[:, idx_annulation]  # toutes les lignes, colonne « annulée »

    # 3. Types numpy → types Python (sinon non sérialisables en JSON)
    return [
        PredictionResponse(annulation=bool(a), probabilite_annulation=float(p))
        for a, p in zip(annulations, probabilites)
    ]


@app.get("/health")
def health() -> dict:
    """Le service est-il en vie, et le modèle chargé ?"""
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/info", response_model=ModelInfo)
def info() -> ModelInfo:
    """Fiche d'identité du modèle servi."""
    model = get_model()
    fiche = state["model_info"]
    return ModelInfo(
        model_name=fiche["model_name"],
        version=fiche["version"],
        trained_on=fiche["trained_on"],
        algorithm=fiche["algorithm"],
        scikit_learn_version=fiche["scikit_learn_version"],
        # Les colonnes sont lues dans le modèle lui-même : c'est ce qu'il attend réellement
        features=list(model.feature_names_in_),
        test_metrics=fiche["test_metrics"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: Booking) -> PredictionResponse:
    """Prédit l'annulation d'une réservation."""
    start = time.perf_counter()

    # Une liste d'UNE réservation → une liste d'UNE prédiction, dont on prend le premier élément
    response = predire(get_model(), [booking])[0]

    # Une ligne de log par appel : entrée, prédiction, durée
    duree_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "POST /predict | entrée={} | annulation={} | probabilité={:.4f} | durée={:.1f} ms",
        booking.model_dump_json(),
        response.annulation,
        response.probabilite_annulation,
        duree_ms,
    )
    return response


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(
    bookings: Annotated[list[Booking], Body(min_length=1, max_length=1000)],
) -> list[PredictionResponse]:
    """Prédit l'annulation de plusieurs réservations (1 à 1 000), dans l'ordre reçu."""
    start = time.perf_counter()
    responses = predire(get_model(), bookings)

    # Pas les entrées ici : 1 000 réservations par ligne rendraient le log illisible
    duree_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "POST /predict/batch | {} réservations | {} annulations prédites | durée={:.1f} ms",
        len(responses),
        sum(r.annulation for r in responses),
        duree_ms,
    )
    return responses
