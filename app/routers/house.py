from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

router = APIRouter()

# --- Train model on startup with realistic data ---
def train_house_model():
    np.random.seed(42)
    n = 500
    area = np.random.randint(500, 5000, n)
    bedrooms = np.random.randint(1, 6, n)
    bathrooms = np.random.randint(1, 4, n)
    age = np.random.randint(0, 50, n)
    location_score = np.random.randint(1, 10, n)
    garage = np.random.randint(0, 3, n)

    price = (
        area * 150 +
        bedrooms * 15000 +
        bathrooms * 10000 -
        age * 2000 +
        location_score * 20000 +
        garage * 12000 +
        np.random.normal(0, 20000, n)
    )

    X = np.column_stack([area, bedrooms, bathrooms, age, location_score, garage])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=4)
    model.fit(X_scaled, price)
    return model, scaler

model, scaler = train_house_model()

class HouseInput(BaseModel):
    area_sqft: float
    bedrooms: int
    bathrooms: int
    age_years: int
    location_score: int  # 1-10
    garage_spaces: int

class HousePrediction(BaseModel):
    predicted_price: float
    price_range_low: float
    price_range_high: float
    confidence: str
    price_per_sqft: float

@router.post("/predict", response_model=HousePrediction)
async def predict_house_price(data: HouseInput):
    X = np.array([[
        data.area_sqft, data.bedrooms, data.bathrooms,
        data.age_years, data.location_score, data.garage_spaces
    ]])
    X_scaled = scaler.transform(X)
    price = float(model.predict(X_scaled)[0])
    price = max(price, 50000)

    margin = price * 0.08
    return HousePrediction(
        predicted_price=round(price, 2),
        price_range_low=round(price - margin, 2),
        price_range_high=round(price + margin, 2),
        confidence="High" if data.location_score >= 7 else "Medium",
        price_per_sqft=round(price / data.area_sqft, 2)
    )

@router.get("/features")
async def get_features():
    return {
        "features": [
            {"name": "area_sqft", "description": "Total area in square feet", "range": "500-5000"},
            {"name": "bedrooms", "description": "Number of bedrooms", "range": "1-6"},
            {"name": "bathrooms", "description": "Number of bathrooms", "range": "1-4"},
            {"name": "age_years", "description": "Age of house in years", "range": "0-50"},
            {"name": "location_score", "description": "Location rating 1-10", "range": "1-10"},
            {"name": "garage_spaces", "description": "Number of garage spaces", "range": "0-3"},
        ]
    }
