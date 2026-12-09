from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

FAILURE_MODEL_PATH = MODELS_DIR / "failure_model.joblib"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_model.joblib"

app = FastAPI(title="MaintenAI Scoring API", version="1.0.0")

failure_pipeline = None
anomaly_pipeline = None


class MachineReading(BaseModel):
    machine_id: str = Field(default="MCH-101")
    machine_type: str = Field(default="L", description="L, M, or H")
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


class PredictionResponse(BaseModel):
    machine_id: str
    failure_probability: float
    predicted_failure: int
    anomaly_flag: bool
    risk_level: str
    top_contributing_features: List[str]


@app.on_event("startup")
def load_models() -> None:
    global failure_pipeline, anomaly_pipeline
    if not FAILURE_MODEL_PATH.exists() or not ANOMALY_MODEL_PATH.exists():
        raise RuntimeError(
            f"Model files not found in {MODELS_DIR}. Run Stage 2 training first."
        )
    failure_pipeline = joblib.load(FAILURE_MODEL_PATH)
    anomaly_pipeline = joblib.load(ANOMALY_MODEL_PATH)


def build_feature_row(payload: MachineReading) -> pd.DataFrame:
    temp_diff_k = payload.process_temperature_k - payload.air_temperature_k
    omega = (payload.rotational_speed_rpm * 2.0 * np.pi) / 60.0
    mechanical_power_w = payload.torque_nm * omega
    wear_torque_strain = payload.tool_wear_min * payload.torque_nm

    return pd.DataFrame(
        [
            {
                "machine_type": payload.machine_type.strip(),
                "air_temperature_k": payload.air_temperature_k,
                "process_temperature_k": payload.process_temperature_k,
                "rotational_speed_rpm": payload.rotational_speed_rpm,
                "torque_nm": payload.torque_nm,
                "tool_wear_min": payload.tool_wear_min,
                "temp_diff_k": temp_diff_k,
                "mechanical_power_w": mechanical_power_w,
                "wear_torque_strain": wear_torque_strain,
            }
        ]
    )


def get_risk_level(prob: float, anomaly: bool) -> str:
    if prob >= 0.75 or (prob >= 0.50 and anomaly):
        return "Critical"
    if prob >= 0.45 or anomaly:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def get_top_features(row_df: pd.DataFrame) -> List[str]:
    # Extract feature importances if available on the underlying estimator
    model = failure_pipeline.named_steps.get("model")
    prep = failure_pipeline.named_steps.get("prep")
    if model is not None and prep is not None and hasattr(model, "feature_importances_"):
        try:
            feature_names = prep.get_feature_names_out()
            importances = model.feature_importances_
            top_idx = np.argsort(importances)[::-1][:3]
            return [str(feature_names[i]).split("__")[-1] for i in top_idx]
        except Exception:
            pass

    # Fallback domain heuristics based on operating values
    drivers = []
    if float(row_df["tool_wear_min"].iloc[0]) >= 180:
        drivers.append("tool_wear_min")
    if float(row_df["temp_diff_k"].iloc[0]) < 8.6:
        drivers.append("temp_diff_k")
    if float(row_df["wear_torque_strain"].iloc[0]) > 10000:
        drivers.append("wear_torque_strain")
    if not drivers:
        drivers = ["torque_nm", "rotational_speed_rpm", "temp_diff_k"]
    return drivers[:3]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "models_loaded": failure_pipeline is not None and anomaly_pipeline is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: MachineReading) -> PredictionResponse:
    if failure_pipeline is None or anomaly_pipeline is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    row_df = build_feature_row(payload)

    prob = float(failure_pipeline.predict_proba(row_df)[0, 1])
    pred = int(prob >= 0.5)

    # IsolationForest returns -1 for anomalies and 1 for normal points
    iso_pred = int(anomaly_pipeline.predict(row_df)[0])
    anomaly_flag = iso_pred == -1

    risk_level = get_risk_level(prob, anomaly_flag)
    top_features = get_top_features(row_df)

    return PredictionResponse(
        machine_id=payload.machine_id,
        failure_probability=round(prob, 4),
        predicted_failure=pred,
        anomaly_flag=anomaly_flag,
        risk_level=risk_level,
        top_contributing_features=top_features,
    )