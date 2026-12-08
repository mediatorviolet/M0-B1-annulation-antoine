"""Schémas Pydantic : format des entrées et des sorties de l'API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Listes fermées de valeurs : ce sont les catégories que le modèle a vues à
# l'entraînement (lues dans le OneHotEncoder du pipeline livré).
HotelType = Literal["City Hotel", "Resort Hotel"]
Month = Literal[
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MarketSegment = Literal[
    "Aviation", "Complementary", "Corporate", "Direct",
    "Groups", "Offline TA/TO", "Online TA", "Undefined",
]
DepositType = Literal["No Deposit", "Non Refund", "Refundable"]
CustomerType = Literal["Contract", "Group", "Transient", "Transient-Party"]

# Exemple affiché (et pré-rempli) dans Swagger : data/exemple_reservation.json
EXEMPLE_RESERVATION = {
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
    "required_car_parking_spaces": 1,
}


class Booking(BaseModel):
    """Une réservation, telle que saisie dans le logiciel de gestion hôtelière.

    Les noms de champs sont ceux du jeu de données d'entraînement :
    le modèle attend exactement ces colonnes.

    Les bornes numériques sont volontairement larges : elles refusent
    l'absurde (valeurs négatives, ordres de grandeur impossibles) sans
    refuser les cas réels du jeu de données (0 adulte, prix à 0, 0 nuit…).
    """

    # extra="forbid" : un champ inconnu (ex. faute de frappe "adult") → 422
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXEMPLE_RESERVATION]})

    hotel: HotelType
    lead_time: int = Field(ge=0, le=1000, description="Jours entre la réservation et l'arrivée")
    arrival_date_month: Month = Field(description="Mois d'arrivée, en anglais")
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=0, le=60)
    children: int = Field(ge=0, le=20)
    market_segment: MarketSegment
    deposit_type: DepositType
    customer_type: CustomerType
    # Pas de Literal ici : ~170 pays connus, et le modèle sait gérer un pays inconnu
    # (OneHotEncoder(handle_unknown="infrequent_if_exist")). On vérifie seulement le format.
    country: str = Field(pattern=r"^[A-Z]{2,3}$", description="Code pays ISO (ex. FRA, PRT, GBR)")
    adr: float = Field(ge=0, le=10_000, description="Prix moyen par nuit (Average Daily Rate), en euros")
    previous_cancellations: int = Field(ge=0, le=100)
    total_of_special_requests: int = Field(ge=0, le=20)
    required_car_parking_spaces: int = Field(ge=0, le=10)


class PredictionResponse(BaseModel):
    """Réponse de /predict."""

    annulation: bool = Field(description="True si le modèle prédit une annulation")
    probabilite_annulation: float = Field(ge=0, le=1, description="Probabilité d'annulation, entre 0 et 1")


class ModelInfo(BaseModel):
    """Réponse de /info."""

    model_name: str
    version: str
    trained_on: date = Field(description="Date d'entraînement")
    algorithm: str
    scikit_learn_version: str
    features: list[str] = Field(description="Colonnes attendues, dans l'ordre de l'entraînement")
    test_metrics: dict[str, float]
