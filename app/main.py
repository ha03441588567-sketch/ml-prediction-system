from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.routers import house, crypto, churn
import uvicorn

app = FastAPI(
    title="ML Prediction System",
    description="Real ML predictions for House Prices, Crypto Trends & Customer Churn",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(house.router, prefix="/api/house", tags=["House Price"])
app.include_router(crypto.router, prefix="/api/crypto", tags=["Crypto Trend"])
app.include_router(churn.router, prefix="/api/churn", tags=["Customer Churn"])

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")

@app.get("/health")
async def health():
    return {"status": "ok", "models": ["house", "crypto", "churn"]}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
