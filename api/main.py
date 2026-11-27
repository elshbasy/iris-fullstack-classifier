"""FastAPI application for Iris classification and inference logging."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import desc, text
from sqlalchemy.orm import Session
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from database import Base, InferenceRecord, engine, get_db


# Train a small, deterministic classifier from scikit-learn's built-in Iris data.
# This keeps the service self-contained: no model download is needed at startup.
_iris = load_iris()
_classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=500, random_state=42),
)
_classifier.fit(_iris.data, _iris.target)
_CLASS_NAMES = [str(name) for name in _iris.target_names]


class IrisFeatures(BaseModel):
    """Four flower measurements, in centimetres."""

    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(gt=0, le=10, description="Sepal length in cm")
    sepal_width: float = Field(gt=0, le=10, description="Sepal width in cm")
    petal_length: float = Field(gt=0, le=10, description="Petal length in cm")
    petal_width: float = Field(gt=0, le=10, description="Petal width in cm")


class PredictionResponse(BaseModel):
    prediction: str
    inference_id: int


class InferenceResponse(BaseModel):
    id: int
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    predicted_species: str
    created_at: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Compose starts the API only after PostgreSQL's health check succeeds.
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Iris Classifier API",
    description=(
        "Predict Iris species from four measurements in centimetres. "
        "Every successful prediction is stored in PostgreSQL."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["health"])
def health(db: Annotated[Session, Depends(get_db)]):
    """Health check that also confirms the database is reachable."""
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - depends on external DB state
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc
    return {"status": "ok", "database": "connected"}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(
    features: IrisFeatures,
    db: Annotated[Session, Depends(get_db)],
):
    """Predict a species and persist the input and result."""
    measurements = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    class_index = int(_classifier.predict(measurements)[0])
    predicted_species = _CLASS_NAMES[class_index]

    record = InferenceRecord(
        sepal_length=features.sepal_length,
        sepal_width=features.sepal_width,
        petal_length=features.petal_length,
        petal_width=features.petal_width,
        predicted_species=predicted_species,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Prediction could not be saved to the database",
        ) from exc

    return PredictionResponse(
        prediction=predicted_species,
        inference_id=record.id,
    )


@app.get("/predictions", response_model=list[InferenceResponse], tags=["prediction"])
def get_predictions(
    db: Annotated[Session, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """Return the most recent inference records (useful for verification)."""
    records = (
        db.query(InferenceRecord)
        .order_by(desc(InferenceRecord.created_at), desc(InferenceRecord.id))
        .limit(limit)
        .all()
    )
    return [
        InferenceResponse(
            id=row.id,
            sepal_length=row.sepal_length,
            sepal_width=row.sepal_width,
            petal_length=row.petal_length,
            petal_width=row.petal_width,
            predicted_species=row.predicted_species,
            created_at=row.created_at.isoformat(),
        )
        for row in records
    ]
