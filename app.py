"""
app.py — API REST (FastAPI) exposant la fonction predict() du modèle ML.

Le modèle est chargé depuis le disque au démarrage du serveur. Le chemin se règle
avec la variable d'environnement MODEL_PATH (défaut : models/random_forest.joblib).

Démarrage :
    uvicorn app:app --reload --host 127.0.0.1 --port 8000
    # ou : python pipeline_prefect.py --flow api

Documentation interactive : http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import main as ml

MODEL_PATH = os.getenv("MODEL_PATH", ml.default_model_path("random_forest"))
state = {"model": None}

EXAMPLE_FEATURES = {
    "age": "[70-80)",
    "gender": "Female",
    "time_in_hospital": 5,
    "num_lab_procedures": 45,
    "num_procedures": 1,
    "num_medications": 16,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 1,
    "number_diagnoses": 9,
    "diag_1": "428",
    "diag_2": "250.01",
    "diag_3": "401",
    "insulin": "Steady",
    "change": "Ch",
    "diabetesMed": "Yes",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle depuis le disque au démarrage du serveur."""
    try:
        state["model"] = ml.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    except FileNotFoundError as error:
        print(f"[ATTENTION] {error}")
    yield
    state["model"] = None


app = FastAPI(
    title="API de prédiction — réadmission hospitalière (diabète)",
    description="Prédit si un patient diabétique sera réadmis sous 30 jours.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    """Corps de la requête : un dictionnaire de caractéristiques du patient."""

    features: Dict[str, Any] = Field(
        ...,
        description=(
            "Caractéristiques du patient (noms et valeurs du CSV diabetic_data.csv). "
            f"Obligatoires : {', '.join(ml.REQUIRED_FEATURES)}. "
            "Les autres variables prennent une valeur par défaut."
        ),
    )

    model_config = {"json_schema_extra": {"example": {"features": EXAMPLE_FEATURES}}}


@app.get("/")
def root() -> dict:
    """Page d'accueil de l'API."""
    return {"message": "API de prédiction en ligne", "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    """Indique si le modèle est chargé."""
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    """Prédit la réadmission sous 30 jours d'un patient.

    Args:
        request: objet JSON {"features": {...}} décrivant le patient.
    Returns:
        {"prediction": 0|1, "label": str, "probability_readmission_30j": float}
    Raises:
        HTTPException 503 : modèle non chargé ; 422 : données invalides ;
        500 : erreur pendant la prédiction.
    """
    if state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non chargé ({MODEL_PATH}). Lancez d'abord : python main.py train",
        )
    try:
        return ml.predict_features(state["model"], request.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {error}") from error
