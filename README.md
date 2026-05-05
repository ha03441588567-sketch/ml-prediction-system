# 🤖 ML Prediction System

> **Production-ready Machine Learning API** with real-time predictions for House Prices, Crypto Trends, and Customer Churn.

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?style=flat-square&logo=scikit-learn)](https://scikit-learn.org)
[![Railway](https://img.shields.io/badge/Deploy-Railway-purple?style=flat-square)](https://railway.app)

---

## 🚀 Live Demo

**[nexus-ml.up.railway.app](https://nexus-ml.up.railway.app)** ← Replace with your URL

---

## 📊 Models

| Model | Algorithm | Use Case |
|-------|-----------|----------|
| 🏠 House Price | Gradient Boosting Regressor | Predict property value |
| ₿ Crypto Signal | Random Forest Classifier | BUY / HOLD / SELL signal |
| 👥 Customer Churn | Gradient Boosting Classifier | Churn risk + recommendations |

---

## ⚡ Features

- **3 ML Models** trained on realistic synthetic data
- **REST API** with full OpenAPI/Swagger docs
- **Beautiful UI** — dark theme dashboard
- **Docker ready** — one command deploy
- **Railway deploy** — free hosting

---

## 🛠 Tech Stack

```
Python 3.11
FastAPI       → REST API framework
scikit-learn  → ML models
NumPy/Pandas  → Data processing
Uvicorn       → ASGI server
Docker        → Containerization
Railway       → Cloud deployment
```

---

## 📁 Project Structure

```
ml-prediction-system/
├── app/
│   ├── main.py              # FastAPI app entry point
│   ├── routers/
│   │   ├── house.py         # House price prediction
│   │   ├── crypto.py        # Crypto trend signal
│   │   └── churn.py         # Customer churn risk
├── static/
│   └── index.html           # Frontend dashboard
├── requirements.txt
├── Dockerfile
├── railway.toml
└── README.md
```

---

## 🔌 API Endpoints

### 🏠 House Price
```http
POST /api/house/predict
Content-Type: application/json

{
  "area_sqft": 1800,
  "bedrooms": 3,
  "bathrooms": 2,
  "age_years": 10,
  "location_score": 7,
  "garage_spaces": 1
}
```
**Response:**
```json
{
  "predicted_price": 385000.0,
  "price_range_low": 354200.0,
  "price_range_high": 415800.0,
  "confidence": "High",
  "price_per_sqft": 213.89
}
```

---

### ₿ Crypto Signal
```http
POST /api/crypto/predict
Content-Type: application/json

{
  "rsi": 32,
  "macd": 1.5,
  "volume_change_pct": 40,
  "price_change_24h": -5.2,
  "ma7_deviation": -3.1,
  "ma30_deviation": 2.4
}
```
**Response:**
```json
{
  "signal": "BUY",
  "confidence_pct": 78.4,
  "probabilities": {"BUY": 78.4, "HOLD": 16.2, "SELL": 5.4},
  "color": "green",
  "advice": "Bullish indicators align. Potential entry opportunity."
}
```

---

### 👥 Customer Churn
```http
POST /api/churn/predict
Content-Type: application/json

{
  "tenure_months": 8,
  "monthly_charges": 85.0,
  "total_charges": 680.0,
  "num_products": 1,
  "support_calls": 6,
  "contract_type": 0,
  "has_internet": 1,
  "satisfaction_score": 2
}
```
**Response:**
```json
{
  "will_churn": true,
  "churn_probability": 82.3,
  "risk_level": "High",
  "top_risk_factors": ["New customer (< 12 months)", "High monthly charges", "Frequent support calls"],
  "recommendation": "Immediate retention action needed. Offer loyalty discount + upgrade."
}
```

---

## 🏃 Run Locally

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/ml-prediction-system
cd ml-prediction-system

# Install
pip install -r requirements.txt

# Run
uvicorn app.main:app --reload

# Open
http://localhost:8000
```

---

## 🐳 Docker

```bash
docker build -t ml-prediction-system .
docker run -p 8000:8000 ml-prediction-system
```

---

## 📖 API Docs

Auto-generated Swagger UI available at:
```
http://localhost:8000/docs
```

---

## 👨‍💻 About

Built as a portfolio project demonstrating:
- Production ML model deployment
- REST API design with FastAPI
- Multi-model ML system architecture
- Docker + Railway cloud deployment

---

## 📜 License

MIT License — free to use for portfolio and commercial projects.
