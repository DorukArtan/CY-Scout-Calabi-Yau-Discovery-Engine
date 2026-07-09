from __future__ import annotations

from fastapi import FastAPI

from cy_scout.models.predict import predict
from cy_scout.schemas import PredictRequest, PredictionResult

app = FastAPI(title="CY-Scout")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict_endpoint(request: PredictRequest) -> PredictionResult:
    return predict(
        request.matrix,
        include_explanation=request.include_explanation,
        top_k=request.top_k,
    )
