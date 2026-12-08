"""Configuration de Loguru : console + fichier logs/api.log."""

import sys
from pathlib import Path

from loguru import logger

LOG_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}"


def setup_logging(log_path: Path) -> None:
    """Configure les sinks Loguru. Peut être appelée plusieurs fois sans doublon."""
    # remove() d'abord : sinon chaque redémarrage du lifespan (ex. un TestClient
    # par test) ajouterait un sink de plus, et chaque ligne serait écrite N fois.
    logger.remove()
    # Console : visible dans le terminal d'uvicorn et dans `docker logs`
    logger.add(sys.stderr, level="INFO", format=LOG_FORMAT)
    # Fichier : rotation à 5 Mo, on garde 7 jours, les anciens fichiers sont zippés
    logger.add(
        log_path,
        level="INFO",
        format=LOG_FORMAT,
        rotation="5 MB",
        retention="7 days",
        compression="zip",
        encoding="utf-8",
    )
