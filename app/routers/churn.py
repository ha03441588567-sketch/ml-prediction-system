from fastapi import APIRouter
from pydantic import BaseModel
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

router = APIRouter()

def train_churn_model():
    np.random.seed(7)
    n = 800
    tenure = np.random.randint(1, 72, n)
    monthly_charges = np.random.uniform(20, 120, n)
    total_charges = tenure * monthly_charges * np.random.uniform(0.8, 1.0, n)
    num_products = np.random.randint(1, 5, n)
    support_calls = np.random.randint(0, 10, n)
    contract_type = np.random.randint(0, 3, n)  # 0=monthly, 1=1yr, 2=2yr
    has_internet = np.random.randint(0, 2, n)
    satisfaction = np.random.randint(1, 6, n)

    churn_prob = (
        0.3 * (tenure < 12) +
        0.2 * (monthly_charges > 80) +
        0.15 * (support_calls > 5) +
        0.25 * (contract_type == 0) +
        0.1 * (satisfaction < 3) -
        0.15 * (num_products > 2)
    )
    churn = (churn_prob + np.random.normal(0, 0.1, n) > 0.4).astype(int)

    X = np.column_stack([tenure, monthly_charges, total_charges,
                          num_products, support_calls, contract_type,
                          has_internet, satisfaction])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1)
    model.fit(X_scaled, churn)
    return model, scaler

model, scaler = train_churn_model()

class ChurnInput(BaseModel):
    tenure_months: int
    monthly_charges: float
    total_charges: float
    num_products: int
    support_calls: int
    contract_type: int       # 0=Monthly, 1=1-Year, 2=2-Year
    has_internet: int        # 0=No, 1=Yes
    satisfaction_score: int  # 1-5

class ChurnPrediction(BaseModel):
    will_churn: bool
    churn_probability: float
    risk_level: str
    top_risk_factors: list
    recommendation: str

@router.post("/predict", response_model=ChurnPrediction)
async def predict_churn(data: ChurnInput):
    X = np.array([[
        data.tenure_months, data.monthly_charges, data.total_charges,
        data.num_products, data.support_calls, data.contract_type,
        data.has_internet, data.satisfaction_score
    ]])
    X_scaled = scaler.transform(X)
    pred = int(model.predict(X_scaled)[0])
    proba = float(model.predict_proba(X_scaled)[0][1])

    risk_factors = []
    if data.tenure_months < 12:
        risk_factors.append("New customer (< 12 months)")
    if data.monthly_charges > 80:
        risk_factors.append("High monthly charges")
    if data.support_calls > 5:
        risk_factors.append("Frequent support calls")
    if data.contract_type == 0:
        risk_factors.append("Month-to-month contract")
    if data.satisfaction_score < 3:
        risk_factors.append("Low satisfaction score")

    risk_level = "High" if proba > 0.7 else "Medium" if proba > 0.4 else "Low"

    recs = {
        "High": "Immediate retention action needed. Offer loyalty discount + upgrade.",
        "Medium": "Monitor closely. Consider proactive outreach and contract upgrade offer.",
        "Low": "Customer stable. Focus on upselling additional products."
    }

    return ChurnPrediction(
        will_churn=bool(pred),
        churn_probability=round(proba * 100, 1),
        risk_level=risk_level,
        top_risk_factors=risk_factors[:3] if risk_factors else ["No major risk factors"],
        recommendation=recs[risk_level]
    )
