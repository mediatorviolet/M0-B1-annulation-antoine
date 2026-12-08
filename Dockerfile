# Linux minimal avec Python 3.11 (~130 Mo, contre ~1 Go pour l'image complète)
FROM python:3.11-slim

# Pas de fichiers .pyc ; logs affichés tout de suite (sans mise en mémoire tampon)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Les dépendances D'ABORD : elles changent rarement, donc Docker garde cette étape en cache.
#    On supprime dans le MÊME RUN les dossiers tests/ livrés avec pandas, numpy, scipy…
#    (~120 Mo inutiles en production). Dans un RUN séparé, ils resteraient dans la couche précédente.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name tests -prune -exec rm -rf {} +

# 2. Le code et le modèle ENSUITE : ils changent souvent
COPY app/ app/
COPY model/cancellation_model.joblib model/model_info.json model/

# Utilisateur sans droits d'administration ; il doit seulement pouvoir écrire ses logs
RUN useradd --create-home appuser && mkdir logs && chown appuser logs
USER appuser

EXPOSE 8000

# Docker appelle /health toutes les 30 s (pas de curl dans l'image slim : on passe par Python)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

# Lancée à chaque démarrage du conteneur ; 0.0.0.0 pour être joignable depuis l'extérieur
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
