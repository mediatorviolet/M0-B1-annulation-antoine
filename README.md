# Escale Atlantique — API de prédiction d'annulation

API REST qui estime, pour une réservation d'hôtel, la probabilité qu'elle soit annulée.
Mission FastIA, brief M0-B1.

## Contexte

Escale Atlantique exploite un hôtel urbain et un resort balnéaire. Environ une réservation sur trois y est annulée, souvent au dernier moment. L'équipe data du client a entraîné un modèle de prédiction d'annulation. Cette API l'expose pour que le logiciel de gestion hôtelière affiche le score **au moment où une réservation est saisie**.

**Le modèle** : `HistGradientBoostingClassifier` (scikit-learn 1.6.1), version 1.0.0, entraîné le 2026-10-27 sur 95 512 réservations.

| Métrique (jeu de test) | Valeur |
|---|---|
| Accuracy | 0,857 |
| F1 | 0,797 |
| ROC AUC | 0,933 |

## Prérequis

- **Python 3.11 ou plus récent**, pour lancer le service en local.
- **Docker**, pour lancer le service en conteneur. Python n'est alors pas nécessaire.

## Lancer en local

```bash
git clone https://github.com/mediatorviolet/M0-B1-annulation-antoine.git
cd M0-B1-annulation-antoine

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload
```

Puis :

- **Santé du service** : http://localhost:8000/health. La réponse attendue est `{"status": "ok", "model_loaded": true}`.
- **Documentation interactive** (Swagger) : http://localhost:8000/docs. Chaque route peut y être testée avec le bouton *Try it out* ; le formulaire de `/predict` est pré-rempli avec une réservation d'exemple.

⚠️ scikit-learn doit rester en version **1.6.1** : c'est celle qui a servi à entraîner le modèle, et le `.joblib` n'est garanti qu'avec elle. Les versions sont figées dans `requirements.txt`.

## Lancer avec Docker

```bash
docker build -t fastia-annulation:dev .
docker run --rm -p 8000:8000 fastia-annulation:dev
```

Pour vérifier, depuis un autre terminal :

```bash
curl http://localhost:8000/health
```

**L'image :**

- Elle part de `python:3.11-slim` et pèse environ **450 Mo une fois décompressée** (130 Mo compressée). Pour le vérifier, faites la somme de la colonne SIZE de `docker history fastia-annulation:dev`. Avec le moteur de stockage containerd, la colonne DISK USAGE de `docker images` affiche environ 580 Mo, parce qu'elle additionne les fichiers décompressés et les archives compressées.
- L'API tourne avec un utilisateur sans droits d'administration (`appuser`).
- Docker appelle `/health` toutes les 30 secondes (`HEALTHCHECK`) : la commande `docker ps` affiche alors `healthy` ou `unhealthy`.
- Les logs sont visibles avec `docker logs <id_du_conteneur>`. Leur heure est en UTC.

**Variables d'environnement (facultatives) :**

| Variable | Défaut | Rôle |
|---|---|---|
| `MODEL_PATH` | `model/cancellation_model.joblib` | Chemin du modèle à charger |
| `LOG_PATH` | `logs/api.log` | Chemin du fichier de logs |

## Utiliser l'API

| Méthode | Route | Rôle |
|---|---|---|
| `GET` | `/health` | Le service est-il en vie, et le modèle chargé ? |
| `POST` | `/predict` | Prédit l'annulation d'une réservation |
| `POST` | `/predict/batch` | Prédit l'annulation de 1 à 1 000 réservations en un seul appel |
| `GET` | `/info` | Fiche du modèle servi : nom, version, date d'entraînement, colonnes attendues, métriques |
| `GET` | `/docs` | Documentation interactive (Swagger) |

### Exemple d'appel à `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @data/exemple_reservation.json
```

Le corps envoyé (`data/exemple_reservation.json`) :

```json
{
  "hotel": "Resort Hotel",
  "lead_time": 164,
  "arrival_date_month": "November",
  "stays_in_weekend_nights": 2,
  "stays_in_week_nights": 5,
  "adults": 2,
  "children": 0,
  "market_segment": "Online TA",
  "deposit_type": "No Deposit",
  "customer_type": "Transient",
  "country": "FRA",
  "adr": 61.2,
  "previous_cancellations": 0,
  "total_of_special_requests": 0,
  "required_car_parking_spaces": 1
}
```

La réponse :

```json
{"annulation": false, "probabilite_annulation": 0.0002650075603368605}
```

### Plusieurs réservations : `/predict/batch`

Le corps est une **liste** de 1 à 1 000 réservations, au même format que pour `/predict`. La réponse est une liste de prédictions, **dans le même ordre** :

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d "[$(cat data/exemple_reservation.json), $(cat data/exemple_reservation.json)]"
```

```json
[{"annulation": false, "probabilite_annulation": 0.0002650075603368605},
 {"annulation": false, "probabilite_annulation": 0.0002650075603368605}]
```

Le lot est traité en un seul appel au modèle : 1 000 réservations prennent environ 0,1 s, contre plus de 30 s en 1 000 appels à `/predict`. Si une seule réservation est invalide, **tout le lot** est refusé en 422, et `loc` indique sa position (à partir de 0) : `["body", 3, "adults"]` désigne la 4ᵉ réservation.

### Les champs d'une réservation

Les 15 champs sont **obligatoires**. Un champ inconnu (une faute de frappe, ou un nom de client par exemple) est refusé.

| Champ | Type | Valeurs acceptées | Signification |
|---|---|---|---|
| `hotel` | texte | `City Hotel`, `Resort Hotel` | Établissement |
| `lead_time` | entier | 0 à 1 000 | Jours entre la réservation et l'arrivée |
| `arrival_date_month` | texte | `January` … `December` (en anglais) | Mois d'arrivée |
| `stays_in_weekend_nights` | entier | 0 à 30 | Nuits de week-end |
| `stays_in_week_nights` | entier | 0 à 60 | Nuits de semaine |
| `adults` | entier | 0 à 60 | Nombre d'adultes |
| `children` | entier | 0 à 20 | Nombre d'enfants |
| `market_segment` | texte | `Aviation`, `Complementary`, `Corporate`, `Direct`, `Groups`, `Offline TA/TO`, `Online TA`, `Undefined` | Canal de vente (TA : agence de voyage, TO : tour-opérateur) |
| `deposit_type` | texte | `No Deposit`, `Non Refund`, `Refundable` | Type d'acompte |
| `customer_type` | texte | `Contract`, `Group`, `Transient`, `Transient-Party` | Type de client |
| `country` | texte | Code pays ISO en majuscules, 2 ou 3 lettres (`FRA`, `PRT`, `GBR`…) | Pays d'origine du client |
| `adr` | décimal | 0 à 10 000 | Prix moyen par nuit (*Average Daily Rate*), en euros |
| `previous_cancellations` | entier | 0 à 100 | Annulations passées du client |
| `total_of_special_requests` | entier | 0 à 20 | Demandes spéciales (lit bébé, étage…) |
| `required_car_parking_spaces` | entier | 0 à 10 | Places de parking demandées |

Les listes de valeurs sont celles que le modèle a vues à l'entraînement. Les bornes numériques sont volontairement larges : elles refusent l'absurde sans refuser les cas réels, comme 0 adulte ou un prix à 0 pour une chambre offerte. Le modèle sait traiter un pays qu'il n'a pas vu à l'entraînement : seul le format du code pays est donc vérifié.

### La réponse

| Champ | Type | Signification |
|---|---|---|
| `annulation` | booléen | `true` si le modèle prédit une annulation, c'est-à-dire si la probabilité dépasse 0,5 |
| `probabilite_annulation` | décimal, entre 0 et 1 | Probabilité estimée d'annulation |

### Codes de retour

| Code | Cas |
|---|---|
| `200` | Prédiction réussie |
| `422` | Entrée invalide : champ manquant ou inconnu, valeur hors liste ou hors bornes, mauvais type. Le corps de la réponse indique le champ fautif (`loc`) et la raison (`msg`). |
| `503` | Modèle non chargé |

## Fonctionnement

- **Chargement au démarrage.** Le *lifespan* de FastAPI charge le modèle **une seule fois**, au démarrage du serveur. Toutes les requêtes l'utilisent ensuite sans le recharger.
- **Validation.** Pydantic (`app/schemas.py`) valide chaque réservation **avant** que la route ne s'exécute : une entrée absurde n'atteint jamais le modèle.
- **Pas de préparation des données dans l'API.** Le `.joblib` est un `Pipeline` scikit-learn qui contient sa propre préparation des données, apprise à l'entraînement : remplissage des valeurs manquantes et `OneHotEncoder`. L'API se contente de lui passer les données brutes, dans un DataFrame d'une ligne avec les mêmes noms de colonnes qu'à l'entraînement.

## Tests

```bash
pytest -v
```

Les 32 tests utilisent le `TestClient` de FastAPI, sans serveur à lancer.

| Test | Ce qu'il vérifie |
|---|---|
| `/health` et documentation | Le service répond, le modèle est chargé, `/predict` est documentée |
| Réservation valide | Code 200, réponse bien formée, probabilité entre 0 et 1, cohérente avec `annulation` |
| Les deux types d'hôtel (paramétré) | Code 200 pour `City Hotel` et `Resort Hotel` |
| Fidélité au modèle (paramétré, 10 réservations du CSV) | L'API renvoie la même probabilité que le modèle appelé directement |
| Valeurs invalides (paramétré, 9 cas) | Code 422 : hôtel inconnu, valeurs négatives, mois en français, code pays mal formé, mauvais type, valeur absurde |
| Champ manquant, champ inconnu | Code 422 |
| Robustesse | Après une erreur 422, le service répond toujours |
| `/info` | La fiche du modèle est renvoyée, et les colonnes attendues par le modèle sont exactement les champs du schéma |
| `/predict/batch` | Une prédiction par réservation, dans l'ordre et identique au modèle ; code 422 pour une liste vide, pour plus de 1 000 réservations, ou si une réservation du lot est invalide (avec sa position) |

Les tests écrivent leurs logs dans `logs/tests.log`, pour ne pas mélanger leurs lignes aux vrais appels de `logs/api.log`.

## Logs

Ils sont écrits avec Loguru, dans la console et dans `logs/api.log`. Chaque appel produit une ligne :

```
2026-12-08 15:20:03.512 | INFO     | POST /predict | entrée={"hotel":"Resort Hotel",...} | annulation=False | probabilité=0.0003 | durée=12.4 ms
2026-12-08 15:20:09.871 | WARNING  | POST /predict | entrée refusée (422) | champs en erreur : ['body.adults']
```

- **Rotation à 5 Mo** : un nouveau fichier est créé quand le fichier courant atteint 5 Mo.
- **Rétention de 7 jours**, avec compression des anciens fichiers en zip.
- Le dossier `logs/` n'est ni versionné (`.gitignore`) ni copié dans l'image Docker (`.dockerignore`).

**RGPD.** Une réservation ne contient aucun identifiant direct : le schéma refuse les champs comme un nom ou un e-mail. En revanche, la combinaison hôtel, mois, durée du séjour, pays et prix peut désigner une réservation précise si on la croise avec le logiciel de l'hôtel. Ces logs sont donc des données pseudonymisées, pas anonymes : leur conservation est limitée (7 jours) et leur accès doit rester restreint.

## Limites et pistes

- **Le seuil de 0,5.** `annulation` vaut `true` dès que la probabilité dépasse 0,5. Ce seuil n'est pas forcément le bon pour l'hôtel : rater une annulation et déclencher une fausse alerte n'ont pas le même coût. La probabilité est renvoyée pour que le logiciel client puisse appliquer son propre seuil.
- **Corrélation n'est pas causalité.** Dans ces données, une réservation avec acompte non remboursable (`Non Refund`) est presque toujours annulée. Ce sont surtout des réservations de groupe passées par des agences, qui les annulent en masse. Le modèle a appris cette corrélation : il ne faut pas en tirer de règle commerciale sans analyse.
- **Équité.** Le modèle utilise le pays d'origine du client. Exiger un acompte plus élevé des profils « à risque » reviendrait à traiter les clients différemment selon leur nationalité, ce qui pose un problème de discrimination et de conformité. Point à approfondir au module 2.
- **Données anciennes.** Le modèle a été entraîné sur des réservations de 2015 à 2017. Les comportements ont pu changer depuis (crise sanitaire, réservation en ligne) : il faudrait surveiller ses performances dans le temps, à partir des logs.

## Bonus

- [x] **`HEALTHCHECK` dans le Dockerfile** : fait.
- [x] **`GET /info`** : fait. La fiche `model/model_info.json` est lue une fois dans le lifespan. Les colonnes attendues sont lues dans le modèle lui-même (`feature_names_in_`) plutôt que dans la fiche : c'est ce que le modèle attend réellement.
- [x] **`POST /predict/batch`** : fait. `/predict` et `/predict/batch` passent par la même fonction `predire()`, qui construit **un seul** DataFrame de N lignes et appelle le modèle une seule fois. Le log du lot contient le nombre de réservations, le nombre d'annulations prédites et la durée, mais pas les entrées.

## Structure du projet

```
app/
  main.py            # application FastAPI : lifespan, /health, /info, /predict, /predict/batch, logs
  schemas.py         # schémas Pydantic : contraintes sur les entrées, format de la réponse
  logging_config.py  # configuration Loguru (console + logs/api.log)
model/
  cancellation_model.joblib   # modèle livré (pipeline scikit-learn), ne pas modifier
  model_info.json             # fiche d'identité du modèle (version, colonnes, métriques)
  train_baseline.py           # script d'entraînement, pour information
data/
  hotel_bookings_sample.csv   # extrait du jeu d'entraînement (1 000 réservations)
  exemple_reservation.json    # exemple de corps de requête pour /predict
tests/
  conftest.py        # fixture `client` (TestClient) ; logs des tests dans logs/tests.log
  test_health.py     # tests de /health et de la documentation
  test_predict.py    # tests de /predict
  test_info.py       # test de /info
  test_predict_batch.py  # tests de /predict/batch
mini-cours/          # supports de cours du brief
Dockerfile           # image de production (python:3.11-slim, non-root, HEALTHCHECK)
.dockerignore        # ce qui n'entre pas dans l'image
pytest.ini           # configuration de pytest
requirements.txt     # dépendances (versions figées)
```

## Données

Extrait de *Hotel Booking Demand* : N. Antonio, A. de Almeida, L. Nunes (2019), *Data in Brief* 22, 41-49. Licence CC BY 4.0.
