from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

router = APIRouter()

def train_crypto_model():
    np.random.seed(99)
    n = 1000
    rsi = np.random.uniform(10, 90, n)
    macd = np.random.uniform(-5, 5, n)
    volume_change = np.random.uniform(-50, 100, n)
    price_change_24h = np.random.uniform(-20, 20, n)
    ma7 = np.random.uniform(-10, 10, n)
    ma30 = np.random.uniform(-15, 15, n)

    # Rule-based labels for realism
    trend = np.where(
        (rsi < 35) & (macd > 0) & (volume_change > 20), 2,   # Strong Buy
        np.where(
            (rsi < 50) & (macd > -1), 1,                      # Buy
            np.where(
                (rsi > 65) & (macd < 0), 0,                   # Sell
                1                                              # Hold
            )
        )
    )

    X = np.column_stack([rsi, macd, volume_change, price_change_24h, ma7, ma30])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    model.fit(X_scaled, trend)
    return model, scaler

model, scaler = train_crypto_model()
LABELS = {0: "SELL", 1: "HOLD", 2: "BUY"}
LABEL_COLORS = {0: "red", 1: "yellow", 2: "green"}

class CryptoInput(BaseModel):
    rsi: float           # 0-100
    macd: float          # positive/negative
    volume_change_pct: float   # % change in volume
    price_change_24h: float    # % price change
    ma7_deviation: float       # % from 7-day MA
    ma30_deviation: float      # % from 30-day MA

class CryptoPrediction(BaseModel):
    signal: str
    confidence_pct: float
    probabilities: dict
    color: str
    advice: str

@router.post("/predict", response_model=CryptoPrediction)
async def predict_crypto_trend(data: CryptoInput):
    X = np.array([[
        data.rsi, data.macd, data.volume_change_pct,
        data.price_change_24h, data.ma7_deviation, data.ma30_deviation
    ]])
    X_scaled = scaler.transform(X)
    pred = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]

    advice_map = {
        0: "Bearish signals detected. Consider reducing position.",
        1: "Market neutral. Hold current position and monitor.",
        2: "Bullish indicators align. Potential entry opportunity."
    }

    return CryptoPrediction(
        signal=LABELS[pred],
        confidence_pct=round(float(max(proba)) * 100, 1),
        probabilities={
            "SELL": round(float(proba[0]) * 100, 1),
            "HOLD": round(float(proba[1]) * 100, 1),
            "BUY": round(float(proba[2]) * 100, 1),
        },
        color=LABEL_COLORS[pred],
        advice=advice_map[pred]
    )
