
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np

# Create simple mock API for testing
app = FastAPI(title="AI Transaction Categorizer (Test Mode)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "AI Transaction Categorizer API", "status": "running"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "categories": ["Dining", "Shopping", "Transportation", "Entertainment", "Healthcare"],
        "version": "1.0.0"
    }

@app.get("/categories")
def categories():
    return {"categories": ["Dining", "Shopping", "Transportation", "Entertainment", "Healthcare"]}

@app.post("/categorize")
def categorize(request: dict):
    text = request.get("transaction_text", "").upper()
    
    # Simple rule-based categorization for testing
    if any(word in text for word in ["STARBUCKS", "MCDONALD", "RESTAURANT", "CAFE"]):
        category = "Dining"
        confidence = 0.95
    elif any(word in text for word in ["WALMART", "TARGET", "AMAZON", "STORE"]):
        category = "Shopping"
        confidence = 0.92
    elif any(word in text for word in ["UBER", "LYFT", "GAS", "SHELL"]):
        category = "Transportation"
        confidence = 0.88
    elif any(word in text for word in ["NETFLIX", "GYM", "THEATER"]):
        category = "Entertainment"
        confidence = 0.90
    elif any(word in text for word in ["CVS", "PHARMACY", "MEDICAL"]):
        category = "Healthcare"
        confidence = 0.93
    else:
        category = "Shopping"  # Default
        confidence = 0.75
    
    return {
        "category": category,
        "confidence": confidence,
        "probabilities": {
            "Dining": 0.95 if category == "Dining" else np.random.uniform(0.01, 0.15),
            "Shopping": 0.92 if category == "Shopping" else np.random.uniform(0.01, 0.15),
            "Transportation": 0.88 if category == "Transportation" else np.random.uniform(0.01, 0.15),
            "Entertainment": 0.90 if category == "Entertainment" else np.random.uniform(0.01, 0.15),
            "Healthcare": 0.93 if category == "Healthcare" else np.random.uniform(0.01, 0.15),
        }
    }

@app.post("/categorize/batch")
def categorize_batch(request: dict):
    transactions = request.get("transactions", [])
    predictions = []
    
    for txn in transactions:
        result = categorize(txn)
        predictions.append(result)
    
    return {
        "predictions": predictions,
        "processing_time": 0.05,
        "total_transactions": len(transactions)
    }

@app.post("/feedback")
def feedback(request: dict):
    return {"message": "Feedback recorded successfully"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
