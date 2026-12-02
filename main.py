from pathlib import Path
import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"

app = FastAPI(
    title="Cloud-Native AI Inference API",
    description="Local demonstration of a Random Forest classification API.",
    version="1.0.0",
)

model = None

class UserDataInput(BaseModel):
    user_id: str = Field(..., min_length=1)
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        print("Random Forest model loaded.")
    else:
        print("Model file missing. Run: python train_model.py")

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time"] = str(time.time() - start)
    return response

@app.get("/")
def home():
    return {
        "message": "Cloud-Native AI demo is running",
        "docs": "/docs",
        "prediction_endpoint": "POST /predict",
        "model_loaded": model is not None
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
async def make_prediction(data: UserDataInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable. Run train_model.py first.")

    try:
        input_features = np.array([[
            data.feature_1, data.feature_2, data.feature_3, data.feature_4
        ]], dtype=float)

        prediction = model.predict(input_features)[0]
        probabilities = model.predict_proba(input_features)[0]
        confidence = float(np.max(probabilities))

        # The report describes database synchronization as mocked/commented-out.
        # This demo therefore does not claim to write to a real cloud database.
        print(f"[MOCK SYNC] user={data.user_id}, prediction={prediction}, confidence={confidence:.4f}")

        return {
            "status": "success",
            "user_id": data.user_id,
            "prediction_class": int(prediction),
            "confidence_score": confidence,
            "sync_status": "mock_only_no_database_connected"
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")
