import pickle
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_VERSION = "v3.0"
VARIANT = "titanic-fare"

app = FastAPI(title="Inference API", version=MODEL_VERSION)

# Загрузка обученной модели
with open("model.pkl", "rb") as file:
    data = pickle.load(file)

model = data["model"]
features = data["features"]
age_median = data["age_median"]


# Входные данные пассажира
class Passenger(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger) -> dict:

    # Преобразование входных данных
    df = pd.DataFrame([passenger.model_dump()])

    # Заполнение пропусков возраста
    df["Age"] = df["Age"].fillna(age_median)

    # Кодирование пола пассажира
    df = pd.get_dummies(
        df, columns=["Sex"], dtype=int
    )

    # Восстановление порядка признаков
    df = df.reindex(
        columns=features, fill_value=0
    )

    # Предсказание стоимости билета
    prediction = float(model.predict(df)[0])

    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "fare_estimate": round(prediction, 2)
    }